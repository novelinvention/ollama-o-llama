"""Runs llama-server processes on a cluster node on the master's behalf, and
can build llama.cpp there.

Used by the node agent (router/cluster/agent.py). The master's RoutingSpawner
(router/cluster/remote.py) sends the same command line it would run locally;
this module swaps in the node's own llama-server binary, keeps only what is
safe, and starts it.

Safety: the master is trusted (it already pushes this agent's code), but the
agent still refuses anything that is not "run llama-server on a model file that
lives in my models dir": no other program, no model path outside models_dir,
and only an allowlist of environment variables.
"""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import signal
import subprocess
import time
import uuid
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

ENV_ALLOWED = {"CUDA_VISIBLE_DEVICES", "GGML_CUDA_P2P", "GGML_CUDA_FORCE_MMQ", "GGML_CUDA_NO_PINNED",
               "GGML_CUDA_GRAPHS_PRE_VOLTA", "LLAMA_SPEC_SAMPLE_TEMP", "LLAMA_SPEC_DRAFT_TOPK"}
KMIC_REPO = "https://github.com/Kmic-68/llama.cpp"
KMIC_BRANCH = "p100-optimizations"


def external_servers(proc_root: Path = Path("/proc")) -> list[dict]:
    """llama-server processes already running on this node that this agent did not
    start (found from /proc command lines, which any user can read). Gives the
    binary path and its arguments, so the node needs no manual setup."""
    out = []
    try:
        pids = [d for d in proc_root.iterdir() if d.name.isdigit()]
    except OSError:
        return out
    for d in pids:
        try:
            argv = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        argv = [a.decode(errors="replace") for a in argv if a]
        if argv and Path(argv[0]).name == "llama-server":
            exe = argv[0]
            try:
                exe = os.readlink(d / "exe")           # the real path, when we may read it
            except OSError:
                pass
            out.append({"pid": int(d.name), "binary": exe, "args": argv[1:]})
    return out


def discover_bins(home: Path, override: str | None = None, proc_root: Path = Path("/proc")) -> dict[str, str]:
    """llama-server binaries on this node, keyed by CUDA arch ("60", "70", ...)
    or "any" for one whose arch is unknown. Per-arch builds made by this agent
    live in ~/llama.cpp-kmic/build-sm<arch>/."""
    found: dict[str, str] = {}
    root = home / "llama.cpp-kmic"
    if root.is_dir():
        for d in sorted(root.glob("build-sm*")):
            b = d / "bin" / "llama-server"
            if b.is_file():
                found[d.name.removeprefix("build-sm")] = str(b)
    running = [e["binary"] for e in external_servers(proc_root)]
    for cand in (override, str(root / "build-opt/bin/llama-server"), str(home / "llama.cpp/build/bin/llama-server"),
                 shutil.which("llama-server"), *running):
        if cand and Path(cand).is_file() and "any" not in found:
            found["any"] = cand
    return found


def pick_bin(bins: dict[str, str], devices: str | None, caps: dict[int, str]) -> str | None:
    """The binary best suited to the GPUs a model will use: one built for that
    exact architecture if there is one, else a generic build, else any build
    (a build for an older arch still runs on a newer card via PTX, only slower to start)."""
    if not bins:
        return None
    try:
        wanted = {caps[int(i)] for i in (devices or "").split(",") if i.strip() and int(i) in caps}
    except ValueError:
        wanted = set()
    if len(wanted) == 1 and (arch := next(iter(wanted))) in bins:
        return bins[arch]
    return bins.get("any") or next(iter(bins.values()))


class LlamaHost:
    def __init__(self, models_dir: Path, home: Path | None = None, bin_override: str | None = None,
                 gpu_caps: Callable[[], dict[int, str]] = lambda: {}, proc_root: Path = Path("/proc")) -> None:
        self.proc_root = proc_root
        self.default_env: dict[str, str] = {}     # this node's own tuning; wins over what the master sends
        self.no_tensor_split_gpus: set[int] = set()   # GPUs that must not be paired in a tensor split (known to crash)
        self.extra_model_dirs: list[Path] = []     # more places models may be loaded from (set by the master)
        self._foreign: dict[str, dict] = {}
        self.models_dir = models_dir.resolve()
        self.home = home or Path.home()
        self.bin_override = bin_override or os.environ.get("LLAMA_SERVER_BIN")
        self.gpu_caps = gpu_caps
        self._procs: dict[str, dict] = {}
        self.build: dict = {"state": "idle"}
        self._build_task: asyncio.Task | None = None

    # ---- running servers ------------------------------------------------
    def bins(self) -> dict[str, str]:
        return discover_bins(self.home, self.bin_override, self.proc_root)

    def _validate(self, args: list[str], env: dict[str, str]) -> tuple[list[str], dict[str, str]]:
        if not all(isinstance(a, str) and "\x00" not in a for a in args):
            raise ValueError("arguments must be plain strings")
        if "-m" not in args or args.index("-m") + 1 >= len(args):
            raise ValueError("no model given (-m)")
        model = Path(args[args.index("-m") + 1]).resolve()
        roots = [self.models_dir, *self.extra_model_dirs]
        if not any(r in model.parents for r in roots) or model.suffix.lower() != ".gguf":
            raise ValueError(f"model must be a .gguf inside one of: {', '.join(map(str, roots))}")
        if not model.is_file():
            raise FileNotFoundError(f"model not on this node: {model}")
        env = {k: str(v) for k, v in env.items() if k in ENV_ALLOWED}
        self._check_pairing(args, env)
        return args, env

    def _check_pairing(self, args: list[str], env: dict[str, str]) -> None:
        """Refuse a tensor-parallel split (-sm tensor) that puts a blocked GPU together with another one."""
        mode = next((args[i + 1] for i, a in enumerate(args[:-1]) if a in ("-sm", "--split-mode")), None)
        if mode != "tensor" or not self.no_tensor_split_gpus:
            return
        visible = env.get("CUDA_VISIBLE_DEVICES")
        gpus = {int(i) for i in visible.split(",") if i.strip().isdigit()} if visible is not None else set(self.gpu_caps())
        if len(gpus) > 1 and gpus & self.no_tensor_split_gpus:
            raise ValueError(f"tensor split (-sm tensor) across GPUs {sorted(gpus)} refused: GPU(s) "
                             f"{sorted(gpus & self.no_tensor_split_gpus)} are excluded from paired tensor operations on this node "
                             "(it crashes llama-server). Use -sm layer, or run one model per card.")

    def _port_of(self, args: list[str]) -> str:
        return args[args.index("--port") + 1] if "--port" in args and args.index("--port") + 1 < len(args) else ""

    async def start(self, args: list[str], env: dict[str, str]) -> dict:
        args, env = self._validate(args, env)
        port = self._port_of(args)
        for sid, p in self._procs.items():          # same model on the same port already up: reuse it
            if p["port"] == port and p["proc"].poll() is None:
                if p["args"] == args:
                    return self.describe(sid)
                raise RuntimeError(f"port {port} is already used by a different llama-server here")
        # A llama-server someone already started for this very model and port: use it as is.
        # (We never kill one we did not start -- stopping it only detaches.)
        model = str(Path(args[args.index("-m") + 1]).resolve())
        for e in external_servers(self.proc_root):
            a = e["args"]
            if "--port" in a and a[a.index("--port") + 1] == port and "-m" in a \
                    and str(Path(a[a.index("-m") + 1]).resolve()) == model:
                sid = f"ext{e['pid']}"
                self._foreign[sid] = {"pid": e["pid"], "port": port, "binary": e["binary"], "started": time.time()}
                logger.info("adopted running llama-server pid %s on port %s", e["pid"], port)
                return self.describe(sid)
        binary = pick_bin(self.bins(), env.get("CUDA_VISIBLE_DEVICES"), self.gpu_caps())
        if binary is None:
            raise FileNotFoundError("no llama-server on this node: build it with POST /cluster/nodes/<node>/build-llama")
        full_env = {**os.environ, **env, **self.default_env}
        proc = subprocess.Popen([binary, *args], env=full_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                start_new_session=True)
        sid = uuid.uuid4().hex[:10]
        self._procs[sid] = {"proc": proc, "args": args, "port": port, "binary": binary, "started": time.time()}
        asyncio.create_task(self._drain(sid, proc, f"port {port}"))
        logger.info("started llama-server %s: %s %s", sid, binary, " ".join(args))
        return self.describe(sid)

    async def _drain(self, sid: str, proc: subprocess.Popen, label: str) -> None:
        """Read the server's output so its pipe can never fill and stall it."""
        try:
            while line := await asyncio.to_thread(proc.stdout.readline):
                logger.info("llama-server[%s]: %s", label, line.decode(errors="replace").rstrip())
        except Exception:  # noqa: BLE001
            logger.warning("log drain for %s stopped", label, exc_info=True)

    def describe(self, sid: str) -> dict:
        if sid in self._foreign:
            f = self._foreign[sid]
            alive = (self.proc_root / str(f["pid"])).exists()
            return {"id": sid, "running": alive, "returncode": None if alive else -1, "port": f["port"],
                    "binary": f["binary"], "started": f["started"], "adopted": True}
        p = self._procs[sid]
        rc = p["proc"].poll()
        return {"id": sid, "running": rc is None, "returncode": rc, "port": p["port"], "binary": p["binary"],
                "started": p["started"]}

    def get(self, sid: str) -> dict | None:
        return self.describe(sid) if sid in self._procs or sid in self._foreign else None

    def running(self) -> list[dict]:
        return [d for sid in [*self._procs, *self._foreign] if (d := self.describe(sid))["running"]]

    async def stop(self, sid: str, grace: float = 10.0) -> dict | None:
        if sid in self._foreign:          # adopted: forget it, never kill what we did not start
            d = self.describe(sid)
            self._foreign.pop(sid)
            return {**d, "running": False, "detached": True}
        p = self._procs.get(sid)
        if p is None:
            return None
        proc = p["proc"]
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(asyncio.to_thread(proc.wait), grace)
            except asyncio.TimeoutError:
                os.killpg(proc.pid, signal.SIGKILL)
                await asyncio.to_thread(proc.wait)
        return self.describe(sid)

    async def stop_all(self) -> None:
        for sid in list(self._procs):
            await self.stop(sid, grace=5.0)

    # ---- building llama.cpp ---------------------------------------------
    def missing_build_tools(self) -> list[str]:
        return [t for t in ("git", "cmake", "nvcc") if shutil.which(t) is None]

    async def start_build(self, archs: list[str]) -> dict:
        """Build the KMIC llama.cpp for each CUDA arch (e.g. ["60", "70"]) into
        ~/llama.cpp-kmic/build-sm<arch>. Runs in the background; poll `self.build`."""
        if self._build_task and not self._build_task.done():
            return self.build
        if missing := self.missing_build_tools():
            raise FileNotFoundError("cannot build here; missing tools: " + ", ".join(missing)
                                    + " (install git, cmake and the CUDA toolkit, then retry)")
        if not archs or not all(a.isdigit() for a in archs):
            raise ValueError("archs must be CUDA compute capabilities like 60 or 70")
        self.build = {"state": "running", "archs": archs, "done": [], "log": [], "started": time.time()}
        self._build_task = asyncio.create_task(self._build(archs))
        return self.build

    async def _sh(self, *cmd: str, cwd: Path | None = None) -> None:
        proc = await asyncio.create_subprocess_exec(*cmd, cwd=cwd, stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.STDOUT)
        async for line in proc.stdout:
            self.build["log"] = (self.build["log"] + [line.decode(errors="replace").rstrip()])[-30:]
        if await proc.wait() != 0:
            raise RuntimeError(f"{' '.join(cmd[:3])} failed (exit {proc.returncode}); see log")

    async def _build(self, archs: list[str]) -> None:
        src = self.home / "llama.cpp-kmic"
        try:
            if not src.is_dir():
                await self._sh("git", "clone", "--depth", "50", "-b", KMIC_BRANCH, KMIC_REPO, str(src))
            for arch in archs:
                bdir = src / f"build-sm{arch}"
                await self._sh("cmake", "-B", str(bdir), f"-DCMAKE_CUDA_ARCHITECTURES={arch}", "-DGGML_CUDA=ON",
                               "-DGGML_CUDA_NCCL=OFF", "-DCMAKE_BUILD_TYPE=Release", cwd=src)
                await self._sh("nice", "cmake", "--build", str(bdir), "--config", "Release", f"-j{os.cpu_count() or 4}",
                               "--target", "llama-server", cwd=src)
                self.build["done"].append(arch)
            self.build["state"] = "done"
        except Exception as e:  # noqa: BLE001
            self.build.update(state="failed", error=f"{type(e).__name__}: {e}")
            logger.warning("llama.cpp build failed: %s", e)
