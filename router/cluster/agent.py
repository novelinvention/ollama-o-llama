"""Node agent: runs on every machine that offers GPUs to the cluster.

    CLUSTER_TOKEN=... python -m router.cluster.agent \\
        --parent http://parent-host:11435 --models-dir /srv/models --port 18500

It does three things:
  * checks in with the parent every `--interval` seconds (this is the
    "register"; an agent that starts after the parent, or outlives a parent
    restart, simply shows up on the next check-in),
  * answers the parent's health probe and serves its model files (with HTTP
    Range, so a copy can resume),
  * copies a model from a peer on the parent's request, into `<models-dir>`,
    only if there is room, verified by size and SHA-256 before it is moved
    into place.

Every route needs the shared token in `X-Cluster-Token`.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import re
import shutil
import io
import json
import signal
import socket
import subprocess
import sys
import tarfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from router.cluster import diag
from router.cluster.llama_host import ENV_ALLOWED, LlamaHost, external_servers
from router.cluster.common import TOKEN_HEADER, resolve_in, sha256_file, tokens_match, validate_model_path
from router.gpu_status import GpuStatusProvider, NvidiaSmiGpuStatusProvider

logger = logging.getLogger(__name__)

_CHUNK = 8 * 1024 * 1024
_RANGE = re.compile(r"^bytes=(\d+)-(\d*)$")


def current_version() -> str:
    """The release this process is running: the VERSION file the master's bundle
    ships. "dev" when run straight from a source checkout."""
    try:
        return (Path(__file__).resolve().parents[2] / "VERSION").read_text().strip()
    except OSError:
        return "dev"


def agent_home() -> Path | None:
    """The install dir (releases/, current, venv/...) when launched by the join
    script's launcher; None when run by hand, which turns self-update off."""
    h = os.environ.get("AGENT_HOME")
    return Path(h) if h else None


def rejected_versions(home: Path | None) -> set[str]:
    """Versions the launcher rolled back from because they would not start."""
    try:
        return set((home / "bad_versions").read_text().split()) if home else set()
    except OSError:
        return set()


def _swap_symlink(link: Path, target: str) -> None:
    tmp = link.with_name(link.name + ".new")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target)
    os.replace(tmp, link)  # atomic: never a moment with no `current`


def _restart_self() -> None:
    os.kill(os.getpid(), signal.SIGTERM)  # clean exit; systemd (Restart=always) starts the new release


async def self_update(token: str, parent: str, desired: str, home: Path, restart=_restart_self, keep: int = 3) -> None:
    """Install release `desired` from the master and restart into it.

    Order matters for safety: download -> check VERSION -> install any changed
    Python requirements -> only then flip `current` (keeping the old one as
    `previous`). The launcher rolls back to `previous` if the new release fails
    to start three times in a row. Raises on any failure, leaving the running
    release untouched."""
    releases = home / "releases"
    stage = releases / f".{desired}.tmp"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    try:
        async with httpx.AsyncClient(timeout=120) as c:
            r = await c.get(f"{parent.rstrip('/')}/cluster/agent.tar.gz", headers={TOKEN_HEADER: token})
            r.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(r.content)) as tar:
            tar.extractall(stage, filter="data")
        got = (stage / "VERSION").read_text().strip()
        if got != desired:
            raise RuntimeError(f"master's bundle is version {got}, expected {desired}")
        cur = home / "current"
        old_req = (cur / "requirements.txt").read_text() if (cur / "requirements.txt").exists() else None
        if old_req != (stage / "requirements.txt").read_text():
            proc = await asyncio.create_subprocess_exec(
                str(home / "venv" / "bin" / "pip"), "install", "-q", "-r", str(stage / "requirements.txt"),
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
            _, err = await proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(f"pip install failed: {err.decode()[-300:]}")
        dest = releases / desired
        shutil.rmtree(dest, ignore_errors=True)
        os.rename(stage, dest)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    if cur.is_symlink():
        _swap_symlink(home / "previous", os.readlink(cur))
    _swap_symlink(cur, str(dest))
    live = {os.path.realpath(home / n) for n in ("current", "previous")}
    for old in sorted((d for d in releases.iterdir() if d.is_dir() and not d.name.startswith(".")),
                      key=lambda d: d.stat().st_mtime)[:-keep]:
        if str(old.resolve()) not in live:
            shutil.rmtree(old, ignore_errors=True)
    logger.info("updated agent to %s; restarting", desired)
    restart()


def scan_models(models_dir: Path) -> list[dict]:
    """Every *.gguf under models_dir as {"path": relative posix path, "size_bytes"}.
    Half-copied files (`*.part`) don't match and so are never advertised."""
    out = []
    root = models_dir.resolve()
    if not root.is_dir():
        return out
    for p in sorted(root.rglob("*.gguf")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        try:
            validate_model_path(rel)
        except ValueError:
            continue  # odd filename: not shareable, so don't advertise it
        out.append({"path": rel, "size_bytes": p.stat().st_size})
    return out


def read_gpu_caps() -> dict[int, str]:
    """GPU index -> CUDA compute capability as "60"/"70"/... (empty without nvidia-smi)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout
        return {int(i): c.strip().replace(".", "") for i, c in (ln.split(",") for ln in out.splitlines() if "," in ln)}
    except Exception:  # noqa: BLE001
        return {}


class UsageTracker:
    """Records when each model file was last in use on this node.

    "In use" = some process holds the file open or memory-mapped (that is how
    llama-server reads a model), found by scanning /proc. A file's idle clock
    starts the first time the agent sees it, so a freshly copied model (or one
    already here when the agent was installed) is never "idle" on day one.
    Persisted so a restart doesn't forget.
    """

    def __init__(self, models_dir: Path, state_file: Path, proc_root: Path = Path("/proc"), clock=time.time) -> None:
        self.models_dir, self.state_file, self.proc_root, self._clock = models_dir, state_file, proc_root, clock
        self.last_used: dict[str, float] = {}
        self.first_seen: dict[str, float] = {}
        try:
            data = json.loads(state_file.read_text())
            self.last_used, self.first_seen = data.get("last_used", {}), data.get("first_seen", {})
        except (OSError, ValueError):
            pass

    def open_models(self) -> set[str]:
        root = str(self.models_dir.resolve()) + "/"
        found: set[str] = set()
        me = str(os.getpid())

        def note(path: str) -> None:
            path = path.removesuffix(" (deleted)")
            if path.startswith(root) and path.endswith(".gguf"):
                found.add(path[len(root):])

        try:
            pids = [d for d in self.proc_root.iterdir() if d.name.isdigit() and d.name != me]
        except OSError:
            return found
        for d in pids:
            try:
                for line in (d / "maps").read_text().splitlines():
                    parts = line.split(None, 5)
                    if len(parts) == 6:
                        note(parts[5])
                for fd in (d / "fd").iterdir():
                    note(os.readlink(fd))
            except OSError:
                continue  # another user's process, or it exited mid-scan
        return found

    def scan_once(self, known: list[str]) -> None:
        now = self._clock()
        changed = False
        for rel in known:
            if rel not in self.first_seen:
                self.first_seen[rel], changed = now, True
        for rel in self.open_models():
            self.last_used[rel], changed = now, True
        if changed:
            tmp = self.state_file.with_name(self.state_file.name + ".tmp")
            tmp.write_text(json.dumps({"last_used": self.last_used, "first_seen": self.first_seen}))
            os.replace(tmp, self.state_file)

    def idle_since(self, rel: str) -> float:
        return max(self.last_used.get(rel, 0.0), self.first_seen.get(rel, self._clock()))


class Transfer:
    def __init__(self, path: str, source_url: str, size_bytes: int) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.path = path
        self.source_url = source_url
        self.size_bytes = size_bytes
        self.state = "queued"  # queued -> downloading -> verifying -> done | failed
        self.bytes_done = 0
        self.error: str | None = None

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("id", "path", "size_bytes", "state", "bytes_done", "error")}


class AgentState:
    def __init__(self, models_dir: Path, token: str, reserve_bytes: int, gpu_status: GpuStatusProvider) -> None:
        self.models_dir = models_dir
        self.token = token
        self.reserve_bytes = reserve_bytes
        self.gpu_status = gpu_status
        self.transfers: dict[str, Transfer] = {}
        self.checkin_interval = 30.0
        self.thermal_watch_c: float | None = None   # at/above this, check in every 5 s so the master sees heat quickly
        self.last_max_temp_c: float | None = None
        self.update_error: str | None = None
        self.poke = asyncio.Event()  # set to check in right now
        self.serving: dict[str, int] = {}  # model path -> peers currently reading it
        self.usage = UsageTracker(models_dir, models_dir / ".agent_usage.json")
        self._caps: tuple[float, dict[int, str]] = (0.0, {})
        self.llama = LlamaHost(models_dir, gpu_caps=self.gpu_caps)
        self.config_file = models_dir / ".agent_config.json"
        try:
            saved = json.loads(self.config_file.read_text())
            self.llama.bin_override = saved.get("llama_server_bin") or self.llama.bin_override
            self.llama.extra_model_dirs = [Path(d) for d in saved.get("extra_model_dirs", []) if Path(d).is_dir()]
            self.llama.default_env = {k: v for k, v in (saved.get("llama_env") or {}).items() if k in ENV_ALLOWED}
            self.llama.no_tensor_split_gpus = {int(i) for i in saved.get("no_tensor_split_gpus", [])}
        except (OSError, ValueError):
            pass
        self._sha_cache: dict[tuple[str, int, int], str] = {}
        self._tasks: set[asyncio.Task] = set()

    def gpu_caps(self) -> dict[int, str]:
        if time.time() - self._caps[0] > 300:
            self._caps = (time.time(), read_gpu_caps())
        return self._caps[1]

    async def sha256(self, path: Path) -> str:
        st = path.stat()
        key = (str(path), st.st_size, st.st_mtime_ns)
        if key not in self._sha_cache:
            self._sha_cache[key] = await asyncio.to_thread(sha256_file, path)
        return self._sha_cache[key]

    def free_bytes(self) -> int:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        return shutil.disk_usage(self.models_dir).free

    async def inventory(self) -> dict:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(self.models_dir)
        models = await asyncio.to_thread(scan_models, self.models_dir)
        open_now = await asyncio.to_thread(self.usage.open_models)
        for m in models:
            m["last_used"] = self.usage.last_used.get(m["path"])
            m["idle_since"] = self.usage.idle_since(m["path"])
            m["in_use"] = m["path"] in open_now
        return {
            "models": models,
            "gpus": await self.gpu_status.read(),
            "disk_free_bytes": usage.free,
            "disk_total_bytes": usage.total,
            "models_dir": str(self.models_dir),
            "info": {"hostname": socket.gethostname(), "agent_version": current_version(),
                     "self_update": agent_home() is not None, "update_error": self.update_error,
                     "rejected_versions": sorted(rejected_versions(agent_home())),
                     "llama": {"bins": self.llama.bins(), "running": self.llama.running(),
                               "external": [{"binary": e["binary"], "args": e["args"]} for e in external_servers()],
                               "build": {k: v for k, v in self.llama.build.items() if k != "log"},
                               "gpu_caps": self.gpu_caps()}},
        }

    def start_fetch(self, t: Transfer, dest: Path, auth_token: str) -> None:
        task = asyncio.create_task(self._fetch(t, dest, auth_token))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _fetch(self, t: Transfer, dest: Path, auth_token: str) -> None:
        part = dest.with_name(dest.name + ".part")
        headers = {TOKEN_HEADER: auth_token}
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            t.state = "downloading"
            async with httpx.AsyncClient(timeout=httpx.Timeout(30, read=None)) as client:
                # Ask the source for its hash first; hashing a big file takes a
                # while on the source, and the answer is cached there.
                want_sha = (
                    await client.get(t.source_url.replace("/agent/files/", "/agent/sha256/"), headers=headers)
                ).raise_for_status().json()["sha256"]
                have = part.stat().st_size if part.exists() else 0
                if have > t.size_bytes:
                    part.unlink()
                    have = 0
                if have < t.size_bytes:
                    req_headers = dict(headers)
                    if have:
                        req_headers["Range"] = f"bytes={have}-"
                    async with client.stream("GET", t.source_url, headers=req_headers) as resp:
                        resp.raise_for_status()
                        if have and resp.status_code != 206:
                            have = 0  # source ignored Range: start over
                        t.bytes_done = have
                        with open(part, "ab" if have else "wb") as f:
                            async for block in resp.aiter_bytes(_CHUNK):
                                await asyncio.to_thread(f.write, block)
                                t.bytes_done += len(block)
            t.state = "verifying"
            if part.stat().st_size != t.size_bytes:
                raise RuntimeError(f"size mismatch: got {part.stat().st_size}, expected {t.size_bytes}")
            got_sha = await asyncio.to_thread(sha256_file, part)
            if got_sha != want_sha:
                part.unlink(missing_ok=True)
                raise RuntimeError("sha256 mismatch after copy; partial file discarded")
            os.replace(part, dest)  # atomic: a file is advertised only when complete
            t.state = "done"
            logger.info("fetched %s (%d bytes)", t.path, t.size_bytes)
        except Exception as e:  # noqa: BLE001 - report any failure on the job
            t.state = "failed"
            t.error = f"{type(e).__name__}: {e}"
            logger.warning("fetch of %s failed: %s", t.path, t.error)


def create_agent_app(state: AgentState) -> FastAPI:
    app = FastAPI(title="ollama-o-llama node agent")
    app.state.agent = state

    @app.middleware("http")
    async def require_token(request: Request, call_next):
        if not tokens_match(state.token, request.headers.get(TOKEN_HEADER)):
            return JSONResponse({"error": "bad or missing cluster token"}, status_code=401)
        return await call_next(request)

    def _path(rel: str) -> Path:
        try:
            return resolve_in(state.models_dir, rel)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    @app.get("/agent/health")
    async def health():
        return {"ok": True, "hostname": socket.gethostname(), "disk_free_bytes": state.free_bytes()}

    @app.get("/agent/inventory")
    async def inventory():
        return await state.inventory()

    @app.get("/agent/sha256/{rel:path}")
    async def sha(rel: str):
        p = _path(rel)
        if not p.is_file():
            raise HTTPException(404, "no such model")
        return {"path": rel, "sha256": await state.sha256(p)}

    @app.get("/agent/files/{rel:path}")
    async def files(rel: str, request: Request):
        p = _path(rel)
        if not p.is_file():
            raise HTTPException(404, "no such model")
        size = p.stat().st_size
        start, status = 0, 200
        if (rng := request.headers.get("range")):
            m = _RANGE.match(rng)
            if not m or int(m.group(1)) >= size:
                raise HTTPException(416, "bad range")
            start, status = int(m.group(1)), 206
        headers = {"Accept-Ranges": "bytes", "Content-Length": str(size - start)}
        if status == 206:
            headers["Content-Range"] = f"bytes {start}-{size - 1}/{size}"

        async def body():
            state.serving[rel] = state.serving.get(rel, 0) + 1
            try:
                with open(p, "rb") as f:
                    f.seek(start)
                    while block := await asyncio.to_thread(f.read, _CHUNK):
                        yield block
            finally:
                state.serving[rel] -= 1

        return StreamingResponse(body(), status_code=status, headers=headers, media_type="application/octet-stream")

    @app.post("/agent/fetch")
    async def fetch(request: Request):
        body = await request.json()
        try:
            rel = validate_model_path(body["path"])
            size = int(body["size_bytes"])
            source_url = str(body["source_url"])
        except (KeyError, ValueError, TypeError) as e:
            raise HTTPException(400, f"bad fetch request: {e}") from None
        dest = _path(rel)
        if dest.is_file() and dest.stat().st_size == size:
            return {"state": "done", "already_present": True, "path": rel}
        for t in state.transfers.values():
            if t.path == rel and t.state in ("queued", "downloading", "verifying"):
                return t.as_dict()  # already in flight: don't start a second copy
        part = dest.with_name(dest.name + ".part")
        already = part.stat().st_size if part.exists() else 0
        needed = max(size - already, 0) + state.reserve_bytes
        free = state.free_bytes()
        if needed > free:
            raise HTTPException(507, f"not enough space: need {needed} bytes (incl. reserve), have {free}")
        t = Transfer(rel, source_url, size)
        state.transfers[t.id] = t
        state.start_fetch(t, dest, state.token)
        return t.as_dict()

    @app.post("/agent/delete")
    async def delete(request: Request):
        """Remove a model to free space. Refuses if anything has it open (a
        running llama-server) or a peer is copying from it right now."""
        try:
            rel = validate_model_path((await request.json())["path"])
        except (KeyError, ValueError, TypeError) as e:
            raise HTTPException(400, f"bad delete request: {e}") from None
        p = _path(rel)
        if not p.is_file():
            raise HTTPException(404, "no such model")
        if state.serving.get(rel, 0) > 0:
            raise HTTPException(409, "a peer is copying this model right now")
        if rel in await asyncio.to_thread(state.usage.open_models):
            raise HTTPException(409, "model is in use")
        size = p.stat().st_size
        p.unlink()
        parent, root = p.parent, state.models_dir.resolve()
        while parent != root and not any(parent.iterdir()):  # tidy empty folders
            parent.rmdir()
            parent = parent.parent
        return {"deleted": rel, "freed_bytes": size}

    @app.get("/agent/diag")
    async def diag_snapshot():
        return await asyncio.to_thread(diag.snapshot, state.models_dir)

    @app.post("/agent/diag/run")
    async def diag_run(request: Request):
        try:
            return await asyncio.to_thread(diag.run_readonly, list((await request.json())["cmd"]))
        except (KeyError, TypeError, ValueError) as e:
            raise HTTPException(400, str(e)) from None

    @app.get("/agent/diag/find")
    async def diag_find(name: str = "llama-server"):
        names = [n for n in name.split(",") if n and "/" not in n][:5]
        return {"names": names, "found": await asyncio.to_thread(diag.find_files, names)}

    @app.post("/agent/diag/probe")
    async def diag_probe(request: Request):
        try:
            return await asyncio.to_thread(diag.probe_local, str((await request.json())["url"]))
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e)) from None

    @app.get("/agent/config")
    async def get_config():
        return {"llama_server_bin": state.llama.bin_override, "file": str(state.config_file),
                "extra_model_dirs": [str(d) for d in state.llama.extra_model_dirs], "llama_env": state.llama.default_env,
                "no_tensor_split_gpus": sorted(state.llama.no_tensor_split_gpus)}

    @app.post("/agent/config")
    async def set_config(request: Request):
        """The settings changeable remotely: where llama-server is, and extra folders models
        may be loaded from. (Nothing else; both are persisted and survive restarts.)"""
        body = await request.json()
        path = body.get("llama_server_bin")
        if path is not None:
            p = Path(str(path))
            if p.name != "llama-server" or not p.is_file() or not os.access(p, os.X_OK):
                raise HTTPException(400, "llama_server_bin must be an executable file named llama-server")
            state.llama.bin_override = str(p)
        if (dirs := body.get("extra_model_dirs")) is not None:
            resolved = []
            for d in dirs:
                p = Path(str(d)).resolve()
                if not p.is_dir() or len(p.parts) < 3 or diag._SECRET.search(str(p)):
                    raise HTTPException(400, f"extra_model_dirs: {d!r} must be an existing, non-root, non-secret folder")
                resolved.append(p)
            state.llama.extra_model_dirs = resolved
        if (env := body.get("llama_env")) is not None:
            if not isinstance(env, dict) or any(k not in ENV_ALLOWED or not re.fullmatch(r"[\w.\-]{1,32}", str(v)) for k, v in env.items()):
                raise HTTPException(400, f"llama_env: only {sorted(ENV_ALLOWED)} with short plain values")
            state.llama.default_env = {k: str(v) for k, v in env.items()}
        if (blocked := body.get("no_tensor_split_gpus")) is not None:
            if not isinstance(blocked, list) or not all(isinstance(i, int) and 0 <= i < 64 for i in blocked):
                raise HTTPException(400, "no_tensor_split_gpus must be a list of GPU numbers")
            state.llama.no_tensor_split_gpus = set(blocked)
        state.config_file.write_text(json.dumps({"llama_server_bin": state.llama.bin_override,
                                                 "extra_model_dirs": [str(d) for d in state.llama.extra_model_dirs],
                                                 "llama_env": state.llama.default_env,
                                                 "no_tensor_split_gpus": sorted(state.llama.no_tensor_split_gpus)}))
        return {"llama_server_bin": state.llama.bin_override, "extra_model_dirs": [str(d) for d in state.llama.extra_model_dirs],
                "llama_env": state.llama.default_env, "no_tensor_split_gpus": sorted(state.llama.no_tensor_split_gpus)}

    @app.post("/agent/restart")
    async def restart():
        """Exit cleanly; systemd (Restart=always) brings the agent straight back."""
        asyncio.get_running_loop().call_later(1.0, _restart_self)
        return {"restarting": True}

    @app.get("/agent/llama")
    async def llama_info():
        return {"bins": state.llama.bins(), "running": state.llama.running(), "build": state.llama.build,
                "gpu_caps": state.gpu_caps()}

    @app.post("/agent/llama/start")
    async def llama_start(request: Request):
        body = await request.json()
        try:
            return await state.llama.start(list(body["args"]), dict(body.get("env") or {}))
        except FileNotFoundError as e:
            raise HTTPException(424, str(e)) from None
        except (KeyError, ValueError, TypeError) as e:
            raise HTTPException(400, f"bad start request: {e}") from None
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from None

    @app.get("/agent/llama/{sid}")
    async def llama_status(sid: str):
        d = state.llama.get(sid)
        if d is None:
            raise HTTPException(404, "unknown llama-server id")
        return d

    @app.post("/agent/llama/{sid}/stop")
    async def llama_stop(sid: str):
        d = await state.llama.stop(sid)
        if d is None:
            raise HTTPException(404, "unknown llama-server id")
        return d

    @app.post("/agent/build-llama")
    async def build_llama(request: Request):
        body = await request.json() if await request.body() else {}
        archs = [str(a) for a in body.get("archs") or sorted(set(state.gpu_caps().values()))]
        try:
            return await state.llama.start_build(archs)
        except FileNotFoundError as e:
            raise HTTPException(424, str(e)) from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    @app.get("/agent/build-llama")
    async def build_status():
        return state.llama.build

    @app.post("/agent/poke")
    async def poke():
        state.poke.set()
        return {"ok": True}

    @app.get("/agent/transfers")
    async def transfers():
        return {"transfers": [t.as_dict() for t in state.transfers.values()]}

    return app


async def usage_loop(state: AgentState, interval: float = 30.0) -> None:
    while True:
        try:
            known = [m["path"] for m in await asyncio.to_thread(scan_models, state.models_dir)]
            await asyncio.to_thread(state.usage.scan_once, known)
        except Exception:  # noqa: BLE001
            logger.exception("usage scan failed")
        await asyncio.sleep(interval)


def apply_policy(state: AgentState, policy: dict) -> None:
    """Settings the master pushes on each check-in. Unknown keys are ignored, so
    a newer master never breaks an older agent."""
    if "reserve_gb" in policy:
        state.reserve_bytes = int(float(policy["reserve_gb"]) * 1024**3)
    if "checkin_interval_s" in policy:
        state.checkin_interval = max(5.0, float(policy["checkin_interval_s"]))
    state.thermal_watch_c = float(policy["thermal_watch_c"]) if "thermal_watch_c" in policy else None


async def checkin_loop(state: AgentState, parent: str, node_id: str, port: int, advertise_url: str | None, interval: float) -> None:
    """Report to the parent forever; every failure is retried next tick, so
    the agent never needs restarting when the parent does. The reply carries
    the master's policy and the release it wants us on."""
    state.checkin_interval = interval
    home = agent_home()
    async with httpx.AsyncClient(timeout=15) as client:
        while True:
            try:
                payload = await state.inventory()
                temps = [g["temperature_c"] for g in payload["gpus"] if g.get("temperature_c") is not None]
                state.last_max_temp_c = max(temps, default=None)
                payload["node_id"] = node_id
                payload["agent_port"] = port
                if advertise_url:
                    payload["agent_url"] = advertise_url
                r = await client.post(f"{parent.rstrip('/')}/cluster/checkin", json=payload,
                                      headers={TOKEN_HEADER: state.token})
                r.raise_for_status()
                reply = r.json()
                if home:  # a good check-in proves this release works: clear the launcher's crash counter
                    (home / "boot_failures").write_text("0")
                apply_policy(state, reply.get("policy") or {})
                desired = reply.get("desired_version")
                busy = any(t.state in ("queued", "downloading", "verifying") for t in state.transfers.values()) \
                    or any(state.serving.values()) or bool(state.llama.running())
                if (home and desired and desired != current_version() and not busy
                        and desired not in rejected_versions(home)):
                    try:
                        await self_update(state.token, parent, desired, home)
                        state.update_error = None
                    except Exception as e:  # noqa: BLE001
                        state.update_error = f"{type(e).__name__}: {e}"
                        logger.warning("self-update to %s failed: %s", desired, state.update_error)
            except Exception as e:  # noqa: BLE001
                logger.warning("check-in with %s failed: %s", parent, e)
            wait = state.checkin_interval
            if state.thermal_watch_c is not None and state.last_max_temp_c is not None \
                    and state.last_max_temp_c >= state.thermal_watch_c:
                wait = min(wait, 5.0)
            try:
                await asyncio.wait_for(state.poke.wait(), wait)
            except asyncio.TimeoutError:
                pass
            state.poke.clear()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parent", required=True, help="router base URL, e.g. http://10.0.0.5:11435")
    ap.add_argument("--models-dir", required=True, type=Path)
    ap.add_argument("--node-id", default=socket.gethostname())
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18500)
    ap.add_argument("--advertise-url", help="URL the parent should use to reach this agent (default: inferred from the check-in source address)")
    ap.add_argument("--interval", type=float, default=30.0, help="seconds between check-ins")
    ap.add_argument("--reserve-gb", type=float, default=20.0, help="free space always left after a copy")
    ap.add_argument("--token-file", type=Path, help="file holding the shared token (else $CLUSTER_TOKEN)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    token = args.token_file.read_text().strip() if args.token_file else os.environ.get("CLUSTER_TOKEN", "")
    if not token:
        raise SystemExit("no cluster token: set CLUSTER_TOKEN or pass --token-file")

    state = AgentState(args.models_dir, token, int(args.reserve_gb * 1024**3), NvidiaSmiGpuStatusProvider())
    app = create_agent_app(state)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if (home := agent_home()):
            (home / "boot_failures").write_text("0")  # this release got as far as serving: not a crash loop
        tasks = [asyncio.create_task(usage_loop(state)),
                 asyncio.create_task(checkin_loop(state, args.parent, args.node_id, args.port, args.advertise_url, args.interval))]
        try:
            yield
        finally:
            for t in tasks:
                t.cancel()
            await state.llama.stop_all()

    app.router.lifespan_context = lifespan
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
