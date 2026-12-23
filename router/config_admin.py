"""Backend of the Config screen: read and edit router.yaml without losing its comments.

router.yaml stays the one source of truth. Every edit goes through ruamel.yaml's round-trip loader (comments, quoting and
flow-style lists of the lines you did not touch survive), is validated by the router's own loader on a temporary copy
before anything is replaced, and keeps a timestamped backup. Changes take effect when the router restarts: the running
process holds the config it loaded at start.
"""
from __future__ import annotations

import hmac
import io
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from fastapi import Request
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq

from router.cluster.remote import local_addresses, refresh_local_addresses
from router.models import (CACHE_TYPES, FLASH_ATTN_MODES, SPLIT_MODES, RouterConfig, load_router_config)

BACKUP_RE = re.compile(r"\.bak-\d{8}-\d{6}$")
KEEP_BACKUPS = 30

# model field -> kind. Anything else in a model's mapping is left exactly as it is.
MODEL_FIELDS: dict[str, str] = {
    "gguf": "str", "port": "int", "host": "str", "engine": "str", "server_bin": "str",
    "ctx_size": "int", "n_gpu_layers": "int", "cuda_visible_devices": "gpus", "tensor_split": "str",
    "split_mode": "str", "parallel": "int", "n_cpu_moe": "int", "flash_attn": "str",
    "cache_type_k": "str", "cache_type_v": "str", "batch_size": "int", "ubatch_size": "int", "threads": "int",
    "temperature": "float", "top_p": "float", "top_k": "int", "min_p": "float", "repeat_penalty": "float",
    "idle_timeout_seconds": "int", "embedding": "bool", "always_on": "bool", "preload": "bool", "jinja": "bool",
    "extra_args": "list", "env": "map",
}


class ConfigError(ValueError):
    """A change the config would not survive (shown to the user as is)."""


def _yaml() -> YAML:
    y = YAML()                      # round-trip
    y.preserve_quotes = True
    y.width = 100000                # never re-wrap a long line
    y.indent(mapping=2, sequence=4, offset=2)
    return y


def to_plain(node: Any) -> Any:
    if isinstance(node, dict):
        return {str(k): to_plain(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [to_plain(v) for v in node]
    if isinstance(node, bool) or node is None:
        return node
    if isinstance(node, int):
        return int(node)
    if isinstance(node, float):
        return float(node)
    return str(node)


def _flow(seq: list) -> CommentedSeq:
    out = CommentedSeq(seq)
    out.fa.set_flow_style()
    return out


def _gpu_set(m) -> set[str] | None:
    """The GPUs a model uses: None = every GPU (cuda_visible_devices unset), empty = CPU only."""
    if m.cuda_visible_devices is None:
        return None
    return {d.strip() for d in str(m.cuda_visible_devices).split(",") if d.strip()}


def _spans(m) -> bool:
    gpus = _gpu_set(m)
    return gpus is None or len(gpus) > 1


def _is_local(host: str) -> bool:
    return host in ("127.0.0.1", "localhost", "::1", "0.0.0.0", "")


def analyze(cfg: RouterConfig) -> list[dict]:
    """Problems the loader accepts but that will bite: each {level, scope, message}."""
    out: list[dict] = []

    def add(level: str, scope: str, message: str) -> None:
        out.append({"level": level, "scope": scope, "message": message})

    seen: dict[tuple[str, int], str] = {}
    for name, m in cfg.models.items():
        key = (m.host, m.port)
        if key in seen:
            add("error", f"model:{name}", f"port {m.port} on {m.host} is also used by {seen[key]!r}")
        seen[key] = name
        if _is_local(m.host):
            if not Path(m.gguf).exists():
                add("warn", f"model:{name}", f"model file not found: {m.gguf}")
            binary = m.server_bin or cfg.llama_server_bin
            if not (Path(binary).is_file() and os.access(binary, os.X_OK)):
                add("warn", f"model:{name}", f"engine binary not found or not executable: {binary}")
    in_config = {n for members in cfg.configurations.values() for n in members}
    for name in cfg.models:
        if name not in in_config:
            add("info", f"model:{name}", "not in any configuration (it only loads when a request asks for it)")
    for cname, members in cfg.configurations.items():
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                ma, mb = cfg.models[a], cfg.models[b]
                ga, gb = _gpu_set(ma), _gpu_set(mb)
                shared = ga is None or gb is None or bool(ga & gb)
                if shared and (_spans(ma) or _spans(mb)):
                    add("warn", f"config:{cname}", f"{a!r} and {b!r} share a GPU and one of them spans several; "
                        "they will likely not fit together")
    for ename, e in cfg.engines.items():
        if not (Path(e["bin"]).is_file() and os.access(e["bin"], os.X_OK)):
            add("warn", f"engine:{ename}", f"binary not found or not executable: {e['bin']}")
    return out


class ConfigStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    # ------------------------------------------------------------------ reading

    def _load(self) -> CommentedMap:
        with open(self.path, "r", encoding="utf-8") as f:
            doc = _yaml().load(f)
        if not isinstance(doc, CommentedMap):
            raise ConfigError(f"{self.path} is not a YAML mapping")
        return doc

    def view(self) -> dict:
        doc = self._load()
        raw = to_plain(doc)
        cfg = load_router_config(self.path)
        models: dict[str, dict] = {}
        for name, m in (raw.get("models") or {}).items():
            c = cfg.models[name]
            path = Path(c.gguf)
            local = _is_local(c.host)
            models[name] = {
                "fields": m,
                "effective": {"split_mode": c.split_mode, "server_bin": c.server_bin or cfg.llama_server_bin,
                              "engine": c.engine or "default", "env": dict(c.env_vars),
                              "gpus": sorted(_gpu_set(c) or []) if _gpu_set(c) is not None else None},
                "gguf_exists": path.exists() if local else None,
                "gguf_bytes": (path.stat().st_size if local and path.exists() else None),
                "used_in": [n for n, mem in cfg.configurations.items() if name in mem],
                "in_groups": [g for g, mem in cfg.groups.items() if name in mem],
                "aliases": [a for a, t in cfg.aliases.items() if t == name],
            }
        engines = {n: {**e, "used_by": [m for m, c in cfg.models.items() if c.engine == n],
                       "exists": Path(e["bin"]).is_file()} for n, e in cfg.engines.items()}
        configs: dict[str, dict] = {}
        for n, members in cfg.configurations.items():
            configs[n] = {"models": list(members), "aliases": dict(cfg.configuration_aliases.get(n, {}))}
        return {
            "path": str(self.path),
            "settings": {"llama_server_bin": cfg.llama_server_bin, "active_configuration": cfg.active_configuration},
            "default_engine": {"bin": cfg.llama_server_bin, "exists": Path(cfg.llama_server_bin).is_file(),
                               "used_by": [m for m, c in cfg.models.items() if not c.server_bin]},
            "engines": engines, "models": models, "aliases": dict(cfg.aliases),
            "groups": {g: list(m) for g, m in cfg.groups.items()},
            "configurations": configs, "warnings": analyze(cfg),
            "enums": {"split_modes": sorted(SPLIT_MODES), "flash_attn": sorted(FLASH_ATTN_MODES),
                      "cache_types": sorted(CACHE_TYPES)},
            "backups": self.backups(),
        }

    # ------------------------------------------------------------------ writing

    def backups(self) -> list[str]:
        return sorted((p.name for p in self.path.parent.glob(self.path.name + ".bak-*") if BACKUP_RE.search(p.name)),
                      reverse=True)

    def _commit(self, doc: CommentedMap) -> None:
        """Validate `doc` with the router's own loader, then back up and replace router.yaml atomically."""
        buf = io.StringIO()
        _yaml().dump(doc, buf)
        text = buf.getvalue()
        fd, tmp = tempfile.mkstemp(prefix=".router-edit-", suffix=".yaml", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
            try:
                load_router_config(tmp)
            except (ValueError, KeyError, TypeError) as exc:
                raise ConfigError(str(exc).replace(tmp, self.path.name)) from None
            stamp = time.strftime("%Y%m%d-%H%M%S")
            backup = self.path.with_name(f"{self.path.name}.bak-{stamp}")
            shutil.copy2(self.path, backup)
            shutil.copymode(self.path, tmp)
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        for old in self.backups()[KEEP_BACKUPS:]:
            try:
                (self.path.parent / old).unlink()
            except OSError:
                pass

    def restore(self, backup_name: str) -> None:
        if backup_name not in self.backups():
            raise ConfigError(f"no such backup: {backup_name}")
        doc = _yaml().load((self.path.parent / backup_name).read_text(encoding="utf-8"))
        self._commit(doc)

    # -- models

    @staticmethod
    def _coerce(key: str, kind: str, value: Any) -> Any:
        try:
            if kind == "int":
                return int(value)
            if kind == "float":
                return float(value)
            if kind == "bool":
                if isinstance(value, str):
                    return value.strip().lower() in ("1", "true", "yes", "on")
                return bool(value)
            if kind == "gpus":
                if isinstance(value, (list, tuple)):
                    return ",".join(str(int(v)) for v in value)
                return str(value).strip()
            if kind == "list":
                if isinstance(value, str):
                    import shlex
                    value = shlex.split(value)
                return _flow([str(v) for v in value])
            if kind == "map":
                if not isinstance(value, dict):
                    raise ValueError("expected a mapping")
                return CommentedMap({str(k): str(v) for k, v in value.items()})
            return str(value)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{key}: {exc}") from None

    def put_model(self, name: str, fields: dict) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_.:\-]+", name or ""):
            raise ConfigError("a model name may use letters, digits and . _ : -")
        unknown = sorted(set(fields) - set(MODEL_FIELDS))
        if unknown:
            raise ConfigError(f"unknown model field(s): {', '.join(unknown)}")
        doc = self._load()
        models = doc.setdefault("models", CommentedMap())
        entry = models.get(name)
        if entry is None:
            if not fields.get("gguf") or fields.get("port") in (None, ""):
                raise ConfigError("a new model needs a gguf path and a port")
            entry = CommentedMap()
            models[name] = entry
        for key, kind in MODEL_FIELDS.items():
            if key not in fields:
                continue
            value = fields[key]
            empty = value is None or (isinstance(value, str) and value == "" and key != "cuda_visible_devices") or \
                (kind in ("list", "map") and not value)
            if empty:
                if key in entry:
                    del entry[key]
                continue
            new = self._coerce(key, kind, value)
            if key in entry and to_plain(entry[key]) == to_plain(new):
                continue                      # unchanged: leave the line (and its comment) alone
            entry[key] = new
        self._commit(doc)

    def delete_model(self, name: str) -> None:
        doc = self._load()
        if name not in (doc.get("models") or {}):
            raise ConfigError(f"no model {name!r}")
        cfg = load_router_config(self.path)
        refs = [f"configuration {c}" for c, m in cfg.configurations.items() if name in m]
        refs += [f"group {g}" for g, m in cfg.groups.items() if name in m]
        refs += [f"alias {a}" for a, t in cfg.aliases.items() if t == name]
        if refs:
            raise ConfigError(f"{name!r} is still used by: {', '.join(refs)}. Remove it from those first.")
        del doc["models"][name]
        self._commit(doc)

    # -- engines

    def put_engine(self, name: str, bin_path: str, description: str = "", env: dict | None = None) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_.\-]+", name or ""):
            raise ConfigError("an engine name may use letters, digits and . _ -")
        if not bin_path:
            raise ConfigError("an engine needs a binary path")
        doc = self._load()
        engines = doc.get("engines")
        if engines is None:
            engines = CommentedMap()
            # right before `models:` reads best; ruamel appends, so insert at the front of the top level
            doc.insert(list(doc.keys()).index("models") if "models" in doc else len(doc), "engines", engines)
        entry = engines.get(name)
        if entry is None:
            entry = CommentedMap()
            engines[name] = entry
        entry["bin"] = bin_path
        if description:
            entry["description"] = description
        elif "description" in entry:
            del entry["description"]
        if env:
            entry["env"] = CommentedMap({str(k): str(v) for k, v in env.items()})
        elif "env" in entry:
            del entry["env"]
        self._commit(doc)

    def delete_engine(self, name: str) -> None:
        doc = self._load()
        if name not in (doc.get("engines") or {}):
            raise ConfigError(f"no engine {name!r}")
        users = [m for m, v in (doc.get("models") or {}).items() if v.get("engine") == name]
        if users:
            raise ConfigError(f"engine {name!r} is used by: {', '.join(users)}. Switch those models first.")
        del doc["engines"][name]
        if not doc["engines"]:
            del doc["engines"]
        self._commit(doc)

    # -- configurations

    def put_configuration(self, name: str, models: list[str], aliases: dict | None = None) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_.\-]+", name or ""):
            raise ConfigError("a configuration name may use letters, digits and . _ -")
        models = [str(m) for m in models]
        doc = self._load()
        configs = doc.setdefault("configurations", CommentedMap())
        if aliases:
            value: Any = CommentedMap()
            value["models"] = _flow(models)
            value["aliases"] = CommentedMap({str(k): str(v) for k, v in aliases.items()})
        else:
            value = _flow(models)
        configs[name] = value
        self._commit(doc)

    def delete_configuration(self, name: str) -> None:
        doc = self._load()
        if name not in (doc.get("configurations") or {}):
            raise ConfigError(f"no configuration {name!r}")
        if doc.get("active_configuration") == name:
            raise ConfigError(f"{name!r} is the startup configuration; pick another one first")
        del doc["configurations"][name]
        self._commit(doc)

    # -- aliases, groups, settings

    def put_aliases(self, aliases: dict) -> None:
        doc = self._load()
        doc["aliases"] = CommentedMap({str(k): str(v) for k, v in aliases.items()})
        self._commit(doc)

    def put_groups(self, groups: dict) -> None:
        doc = self._load()
        doc["groups"] = CommentedMap({str(k): _flow([str(x) for x in v]) for k, v in groups.items()})
        self._commit(doc)

    def put_settings(self, active_configuration: str | None = None, llama_server_bin: str | None = None) -> None:
        doc = self._load()
        if active_configuration is not None:
            doc["active_configuration"] = active_configuration
        if llama_server_bin:
            doc["llama_server_bin"] = llama_server_bin
        self._commit(doc)


# ----------------------------------------------------------------------
# HTTP routes
# ----------------------------------------------------------------------

LOOPBACK = {"127.0.0.1", "::1", "localhost", "testclient"}
DEFAULT_RESTART = ["systemctl", "--user", "restart", "ollama-o-llama"]


def admin_settings(store: ConfigStore) -> dict:
    """The optional top-level `admin:` section: token_file (writes need that token) and restart_command."""
    try:
        return to_plain(store._load().get("admin") or {})
    except Exception:
        return {}


def sent_token(request: Request) -> str:
    """The admin token a caller sent: header, or the cookie the web pages set (event streams cannot send headers)."""
    return request.headers.get("x-admin-token") or unquote(request.cookies.get("admin_token", ""))


def token_matches(token_file, request: Request) -> bool:
    try:
        want = Path(str(token_file)).expanduser().read_text().strip()
    except OSError:
        return False
    return bool(want) and hmac.compare_digest(sent_token(request).encode(), want.encode())


def control_guard(router_config: RouterConfig):
    """The gate for loading, unloading and switching models and for reading prompts: always open to this machine,
    open to other computers only with the admin token. Returns a function that raises 403 otherwise."""
    from router.app import OllamaHTTPError

    store = ConfigStore(router_config.raw_path) if router_config.raw_path else None
    own: set[str] = set(local_addresses()) - {"", "0.0.0.0"}
    state: dict = {}

    def require(request: Request) -> None:
        host = request.client.host if request.client else ""
        if host in LOOPBACK or host in refresh_local_addresses(own, state):
            return
        token_file = admin_settings(store).get("token_file") if store else None
        if token_file and token_matches(token_file, request):
            return
        how = "send the admin token" if token_file else "set admin.token_file in router.yaml and use that token"
        raise OllamaHTTPError(403, f"only allowed from the router's own machine: from here, {how}")

    return require


def install(app, router_config: RouterConfig, gpu_status, process_manager) -> None:
    """Add the /router/config routes. Writing is the one thing here that can run code (a model's engine binary and
    arguments), so it is limited: with `admin.token_file` set in router.yaml a write needs that token in the
    X-Admin-Token header; without it, writes are accepted only from this machine. Reading is open like the rest."""
    import subprocess
    from router.app import OllamaHTTPError

    if router_config.raw_path is None:
        return
    store = ConfigStore(router_config.raw_path)
    own_addresses: set[str] = set(local_addresses()) - {"", "0.0.0.0"}
    own_state: dict = {}
    app.state.admin_require = lambda request: require(request)      # the same gate guards the log cleanup

    def mode() -> str:
        return "token" if admin_settings(store).get("token_file") else "loopback"

    def allowed(request: Request) -> bool:
        token_file = admin_settings(store).get("token_file")
        if token_file:
            return token_matches(token_file, request)
        host = request.client.host if request.client else ""
        # this machine, whether the browser used localhost or the machine's own LAN address
        return host in LOOPBACK or host in refresh_local_addresses(own_addresses, own_state)

    def require(request: Request) -> None:
        if not allowed(request):
            how = ("send the admin token (X-Admin-Token)" if mode() == "token"
                   else "change config from the router's own machine, or set admin.token_file in router.yaml")
            raise OllamaHTTPError(403, f"changing the config is not allowed from here: {how}")

    async def full_view(request: Request) -> dict:
        view = store.view()
        view["auth"] = {"mode": mode(), "can_write": allowed(request)}
        view["gpus"] = await gpu_status.read()
        view["live_active"] = process_manager.active_configuration()
        view["loaded"] = process_manager.loaded_models()
        view["restart_needed"] = _restart_needed()
        return view

    def _restart_needed() -> bool:
        try:
            return store.path.stat().st_mtime > _STARTED_AT
        except OSError:
            return False

    _STARTED_AT = time.time()

    def guarded(fn, *a, **kw):
        try:
            fn(*a, **kw)
        except ConfigError as exc:
            raise OllamaHTTPError(400, str(exc))

    @app.get("/router/config")
    async def config_view(request: Request) -> dict:
        try:
            return await full_view(request)
        except (ConfigError, ValueError) as exc:
            raise OllamaHTTPError(500, f"router.yaml cannot be read: {exc}")

    @app.put("/router/config/models/{name}")
    async def config_put_model(name: str, request: Request) -> dict:
        require(request)
        body = await request.json()
        guarded(store.put_model, name, body.get("fields", body))
        return await full_view(request)

    @app.delete("/router/config/models/{name}")
    async def config_delete_model(name: str, request: Request) -> dict:
        require(request)
        guarded(store.delete_model, name)
        return await full_view(request)

    @app.put("/router/config/engines/{name}")
    async def config_put_engine(name: str, request: Request) -> dict:
        require(request)
        body = await request.json()
        guarded(store.put_engine, name, str(body.get("bin") or ""), str(body.get("description") or ""),
                body.get("env") or {})
        return await full_view(request)

    @app.delete("/router/config/engines/{name}")
    async def config_delete_engine(name: str, request: Request) -> dict:
        require(request)
        guarded(store.delete_engine, name)
        return await full_view(request)

    @app.post("/router/config/engines/check")
    async def config_check_engine(request: Request) -> dict:
        require(request)
        body = await request.json()
        binary = str(body.get("bin") or "")
        if not (Path(binary).is_file() and os.access(binary, os.X_OK)):
            return {"ok": False, "output": "not found or not executable"}
        try:
            run = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=10)
            text = (run.stdout + run.stderr).strip().splitlines()
            return {"ok": run.returncode == 0, "output": "\n".join(text[-3:])}
        except (OSError, subprocess.SubprocessError) as exc:
            return {"ok": False, "output": str(exc)}

    @app.put("/router/config/configurations/{name}")
    async def config_put_configuration(name: str, request: Request) -> dict:
        require(request)
        body = await request.json()
        guarded(store.put_configuration, name, body.get("models") or [], body.get("aliases") or {})
        return await full_view(request)

    @app.delete("/router/config/configurations/{name}")
    async def config_delete_configuration(name: str, request: Request) -> dict:
        require(request)
        guarded(store.delete_configuration, name)
        return await full_view(request)

    @app.put("/router/config/aliases")
    async def config_put_aliases(request: Request) -> dict:
        require(request)
        guarded(store.put_aliases, (await request.json()).get("aliases") or {})
        return await full_view(request)

    @app.put("/router/config/groups")
    async def config_put_groups(request: Request) -> dict:
        require(request)
        guarded(store.put_groups, (await request.json()).get("groups") or {})
        return await full_view(request)

    @app.put("/router/config/settings")
    async def config_put_settings(request: Request) -> dict:
        require(request)
        body = await request.json()
        guarded(store.put_settings, body.get("active_configuration"), body.get("llama_server_bin"))
        return await full_view(request)

    @app.post("/router/config/restore")
    async def config_restore(request: Request) -> dict:
        require(request)
        guarded(store.restore, str((await request.json()).get("name") or ""))
        return await full_view(request)

    @app.post("/router/config/restart")
    async def config_restart(request: Request) -> dict:
        """Restart the router so a saved config takes effect. Every loaded model is unloaded and the startup
        configuration loads again."""
        require(request)
        cmd = admin_settings(store).get("restart_command") or DEFAULT_RESTART
        if isinstance(cmd, str):
            import shlex
            cmd = shlex.split(cmd)
        subprocess.Popen([str(c) for c in cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
        return {"restarting": True, "command": [str(c) for c in cmd]}
