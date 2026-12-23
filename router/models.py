"""Model registry: what router.yaml declares, loaded into typed config.

Deliberately dumb -- no validation beyond "the fields are present and the
right type" (split_mode's small enum check is the one deliberate
exception -- see load_router_config). Phase 5's config hot-reload /
friendlier error messages can build on top of this; v1 just needs
something process_manager.py can hand a ModelConfig to and get a
llama-server command line out of.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

# llama-server's --split-mode values. "none" keeps a model on one GPU; "layer" (llama.cpp's default) gives whole layers
# to each GPU; "row" splits tensor rows and needs a fast link between cards; "tensor" is the tensor-parallel split.
SPLIT_MODES = frozenset({"none", "layer", "row", "tensor"})

# llama-server's --flash-attn values and the KV-cache dtypes -ctk/-ctv
# accept (the subset worth validating at load time -- a typo here would
# otherwise only surface as a llama-server startup failure).
FLASH_ATTN_MODES = frozenset({"on", "off", "auto"})
CACHE_TYPES = frozenset({"f32", "f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl"})


@dataclass(frozen=True)
class ModelConfig:
    name: str
    gguf: str
    port: int
    ctx_size: int = 8192
    n_gpu_layers: int = 99
    cuda_visible_devices: str | None = None
    # Comma-separated per-GPU ratios (e.g. "1,1") for a model too big for one card, passed to --tensor-split.
    # None means "don't pass the flag".
    tensor_split: str | None = None
    # llama-server's --split-mode: "none" | "layer" | "row". None means
    # "don't pass the flag" (llama-server's own default is "layer").
    # See SPLIT_MODES' comment above for which to pick and why.
    split_mode: str | None = None
    embedding: bool = False
    always_on: bool = False
    # Load this model eagerly when the router starts, instead of waiting
    # for its first request -- for a model kept on slow storage where the
    # whole point is to pay the load cost once and never again. Seeds
    # ProcessManager's runtime pinned-set at startup (see
    # ProcessManager.preload_pinned/pin/unpin) so a preloaded model is
    # also protected from idle eviction by default, same as always_on --
    # but that starting protection is then a live, mutable, per-model
    # state a caller can override at runtime via /router/models/*
    # endpoints, not something that requires editing router.yaml and
    # restarting.
    preload: bool = False
    idle_timeout_seconds: int = 600
    host: str = "127.0.0.1"
    # Server-side SAMPLING DEFAULTS (llama-server's --temp/--top-p/
    # --top-k/--min-p/--repeat-penalty) -- distinct from ctx_size/
    # n_gpu_layers/tensor_split above, which are process-launch
    # constraints a request can never override. These are only the
    # FALLBACK a request uses when it doesn't specify its own (see
    # router/translate.py -- only "temperature" is ever forwarded
    # per-request from an Ollama client's `options`, top_p/top_k/min_p/
    # repeat_penalty never are), so setting them here is the only way
    # this router applies a model publisher's recommended sampling
    # settings for a client (like the client application) that doesn't set its own.
    # None means "don't pass the flag" (llama-server's own built-in
    # default applies).
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    # llama-server's --jinja -- render the GGUF's own embedded chat
    # template via its full Jinja engine instead of llama.cpp's simpler
    # built-in template matcher. Off by default (matches llama-server's
    # own default); a model whose template needs real Jinja features
    # (e.g. Qwen3-Coder's tool-calling-aware template) should set this,
    # per that model's own publisher-recommended run command.
    jinja: bool = False
    # llama-server's --parallel: request slots in one process, which share ctx_size and a prompt cache. Defaults to 1,
    # so a request gets the whole context and unrelated jobs never reuse each other's slots. Raise it per model only
    # once you have checked it is safe for that model's traffic.
    parallel: int = 1
    # Fit-a-big-MoE-on-fewer-GPUs knobs. n_cpu_moe is llama-server's
    # --n-cpu-moe N: keep the MoE EXPERT weights of the first N layers
    # in system RAM (the CPU runs those expert matmuls; only the small
    # activation vector crosses PCIe per token) while attention/shared
    # weights and the KV cache stay on the GPU -- the way a ~20GB MoE
    # like Qwen3.6-35B-A3B runs on one 16GB card. Tune N down until VRAM
    # is nearly full: every layer moved back onto the GPU is faster, but
    # spilling past VRAM is a sharp cliff, not a gentle slope.
    n_cpu_moe: int | None = None
    # --flash-attn on|off|auto (needed for a quantized V cache).
    flash_attn: str | None = None
    # -ctk/-ctv: KV-cache dtype (e.g. "q8_0" halves f16's KV memory).
    cache_type_k: str | None = None
    cache_type_v: str | None = None
    # -b/-ub: logical/physical batch sizes (prompt-processing speed vs.
    # compute-buffer VRAM; ggml-org's own gpt-oss guide uses 4096/4096).
    batch_size: int | None = None
    ubatch_size: int | None = None
    # -t: CPU threads for generation -- matters once experts run on CPU.
    threads: int | None = None
    # Verbatim extra llama-server arguments, appended last -- an escape
    # hatch for one-off flags not worth a typed field, chiefly
    # `--chat-template-kwargs '{"enable_thinking": false}'` to turn a
    # reasoning model's thinking phase off (a per-model launch setting, not
    # something a client request can select through this router).
    extra_args: tuple[str, ...] = ()
    # The engine this model is bound to, when it is not the router's llama-server (e.g. a custom engine for
    # one model). It is started with the same command line command_line() builds, so it must accept (or its
    # launcher must translate) -m/-c/--host/--port and answer llama-server's /health and /v1/chat/completions.
    server_bin: str | None = None
    # Extra environment variables for this model's server process only (the service's own environment applies to every
    # model), e.g. LLAMA_SPEC_SAMPLE_TEMP for one model that runs at temperature 1.0.
    env_vars: tuple[tuple[str, str], ...] = ()
    # The named engine (router.yaml `engines:`) this model runs on, for display and editing; server_bin/env_vars already
    # carry its binary and variables once resolved. None = the router's default llama-server.
    engine: str | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def command_line(self, llama_server_bin: str) -> list[str]:
        """Build the llama-server invocation for this model.

        Kept as a method on ModelConfig (rather than free-standing in
        process_manager.py) so the mapping from declared model config to
        actual CLI flags is visible in one place, next to the fields it
        reads.
        """
        cmd = [
            self.server_bin or llama_server_bin,
            "-m", self.gguf,
            "-c", str(self.ctx_size),
            "-ngl", str(self.n_gpu_layers),
            "--parallel", str(self.parallel),
        ]
        if self.tensor_split is not None:
            cmd += ["--tensor-split", self.tensor_split]
        if self.split_mode is not None:
            cmd += ["--split-mode", self.split_mode]
        cmd += [
            "--host", self.host,
            "--port", str(self.port),
        ]
        if self.embedding:
            cmd.append("--embedding")
        # "is not None", not truthiness -- 0.0 is a real, meaningful
        # min_p/temperature value, not "unset".
        if self.temperature is not None:
            cmd += ["--temp", str(self.temperature)]
        if self.top_p is not None:
            cmd += ["--top-p", str(self.top_p)]
        if self.top_k is not None:
            cmd += ["--top-k", str(self.top_k)]
        if self.min_p is not None:
            cmd += ["--min-p", str(self.min_p)]
        if self.repeat_penalty is not None:
            cmd += ["--repeat-penalty", str(self.repeat_penalty)]
        if self.jinja:
            cmd.append("--jinja")
        if self.n_cpu_moe is not None:
            cmd += ["--n-cpu-moe", str(self.n_cpu_moe)]
        if self.flash_attn is not None:
            cmd += ["--flash-attn", self.flash_attn]
        if self.cache_type_k is not None:
            cmd += ["-ctk", self.cache_type_k]
        if self.cache_type_v is not None:
            cmd += ["-ctv", self.cache_type_v]
        if self.batch_size is not None:
            cmd += ["-b", str(self.batch_size)]
        if self.ubatch_size is not None:
            cmd += ["-ub", str(self.ubatch_size)]
        if self.threads is not None:
            cmd += ["-t", str(self.threads)]
        cmd += list(self.extra_args)
        return cmd

    def env(self, base_env: dict[str, str]) -> dict[str, str]:
        env = dict(base_env)
        if self.cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices
        env.update(dict(self.env_vars))
        return env


@dataclass(frozen=True)
class ListenConfig:
    host: str = "127.0.0.1"    # this machine only unless router.yaml opens it: there is no login
    # NOT Ollama's 11434 by default.
    port: int = 11435


@dataclass(frozen=True)
class RouterConfig:
    listen: ListenConfig
    models: dict[str, ModelConfig]
    llama_server_bin: str
    # Alternate names a request's "model" field may use, mapped to the
    # real (canonical) model name declared under `models:`. Lets a
    # client that still says e.g. "nomic-embed-text" reach the model
    # actually named "embed" here -- the whole point being an Ollama
    # client can keep using names it already knows (its own config
    # never has to change) while router.yaml is free to name things by
    # role instead of by whatever model happens to be running.
    aliases: dict[str, str] = field(default_factory=dict)
    # A group name -> the real model names it load-balances across. Unlike
    # an alias (one name -> one fixed target), a group name resolves to a
    # DIFFERENT member depending on runtime load -- router/load_balancer.py
    # does that picking, at request time, using live data (Telemetry's
    # in-flight counts + ProcessManager's last-used timestamps), not
    # anything RouterConfig itself can resolve statically. RouterConfig
    # only holds the declared membership.
    groups: dict[str, list[str]] = field(default_factory=dict)
    # Named sets of models meant to be the whole active set at once. Unlike a group (one name resolved to the least busy
    # member per request), a configuration is switched explicitly: ProcessManager.activate_configuration unloads what is
    # not in it and pins and loads what is.
    configurations: dict[str, list[str]] = field(default_factory=dict)
    # Which configuration this machine should come up in -- only meaningful
    # when `configurations` is non-empty; None otherwise (no config-
    # switching feature in use, e.g. router.yaml.example or a deployment
    # that hasn't opted in). router/app.py's lifespan uses this in place
    # of the plain preload_pinned() startup path when set.
    active_configuration: str | None = None
    # Per-configuration alias overrides: a configuration may be written as
    # `{models: [...], aliases: {alias: model}}` instead of a plain list. While
    # that configuration is active, those aliases point at the given model
    # INSTEAD of the global `aliases:` target -- this is how a profile can run
    # the same role (e.g. "gemma4:e2b") from a different copy of a model on a
    # different GPU without the client changing the name it asks for.
    configuration_aliases: dict[str, dict[str, str]] = field(default_factory=dict)
    # Named LLM engines: name -> {"bin": path, "description": text, "env": {VAR: value}}. A model says `engine: name`
    # instead of repeating a binary path and its environment.
    engines: dict[str, dict] = field(default_factory=dict)
    # Mutable on purpose (RouterConfig itself is frozen): the overrides of the
    # configuration activated most recently, set by ProcessManager.
    _alias_overrides: dict[str, str] = field(default_factory=dict, compare=False, repr=False)
    raw_path: Path | None = field(default=None, compare=False)

    def configuration_models(self, name: str) -> list[str]:
        try:
            return list(self.configurations[name])
        except KeyError:
            known = ", ".join(sorted(self.configurations)) or "(none declared)"
            raise KeyError(f"no configuration {name!r} in router config -- known configurations: {known}") from None

    def resolve(self, name: str) -> str:
        """Canonicalize `name` -- an alias becomes the real model name it
        points at; anything else (including an already-canonical name, or
        a group name -- groups are resolved separately, at request time,
        by router/load_balancer.py, not here) passes through unchanged.
        Callers (router/app.py's request handlers) MUST resolve before
        calling anything on ProcessManager -- ProcessManager keys its
        internal state by whatever string it's given, so an unresolved
        alias and its canonical name would be treated as two different
        models and spawn two `llama-server` processes fighting over the
        same port."""
        if name in self._alias_overrides:
            return self._alias_overrides[name]
        return self.aliases.get(name, name)

    def apply_configuration_aliases(self, configuration: str | None) -> None:
        """Make `configuration`'s alias overrides (if it declares any) the live
        ones; called once a configuration finishes activating."""
        self._alias_overrides.clear()
        if configuration:
            self._alias_overrides.update(self.configuration_aliases.get(configuration, {}))

    def model(self, name: str) -> ModelConfig:
        try:
            return self.models[name]
        except KeyError:
            known = ", ".join(sorted(self.models)) or "(none declared)"
            raise KeyError(f"no model {name!r} in router config -- known models: {known}") from None


def _spans_several_gpus(m: dict) -> bool:
    return len([d for d in str(m.get("cuda_visible_devices") or "").split(",") if d.strip()]) > 1


def _sets_split_mode(m: dict) -> bool:
    return any(str(a) in ("-sm", "--split-mode") for a in (m.get("extra_args") or []))


def load_router_config(path: str | Path) -> RouterConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}

    listen_raw = raw.get("listen", {})
    listen = ListenConfig(
        host=listen_raw.get("host", "127.0.0.1"),
        port=int(listen_raw.get("port", 11435)),
    )

    engines: dict[str, dict] = {}
    for ename, e in (raw.get("engines") or {}).items():
        e = e or {}
        if not e.get("bin"):
            raise ValueError(f"engine {ename!r} in {path} is missing 'bin'")
        engines[str(ename)] = {"bin": str(e["bin"]), "description": str(e.get("description") or ""),
                               "env": {str(k): str(v) for k, v in (e.get("env") or {}).items()}}

    models: dict[str, ModelConfig] = {}
    for name, m in (raw.get("models") or {}).items():
        if "port" not in m:
            raise ValueError(f"model {name!r} in {path} is missing a 'port'")
        if "gguf" not in m:
            raise ValueError(f"model {name!r} in {path} is missing 'gguf'")
        split_mode = m.get("split_mode")
        if split_mode is not None and split_mode not in SPLIT_MODES:
            raise ValueError(
                f"model {name!r} in {path} has split_mode {split_mode!r} -- "
                f"must be one of {sorted(SPLIT_MODES)}"
            )
        if split_mode is None and _spans_several_gpus(m) and not _sets_split_mode(m):
            # Policy: a model that needs more than one GPU uses the tensor split (about 50% faster
            # generation than layer split on this hardware). Say `split_mode: layer` (or put -sm in
            # extra_args) to override -- e.g. a model on a node whose GPU must not be tensor-paired.
            split_mode = "tensor"
        flash_attn = m.get("flash_attn")
        if isinstance(flash_attn, bool):
            # An unquoted `on`/`off` in YAML 1.1 parses as a boolean.
            flash_attn = "on" if flash_attn else "off"
        if flash_attn is not None and flash_attn not in FLASH_ATTN_MODES:
            raise ValueError(
                f"model {name!r} in {path} has flash_attn {flash_attn!r} -- "
                f"must be one of {sorted(FLASH_ATTN_MODES)}"
            )
        for cache_key in ("cache_type_k", "cache_type_v"):
            if m.get(cache_key) is not None and m[cache_key] not in CACHE_TYPES:
                raise ValueError(
                    f"model {name!r} in {path} has {cache_key} {m[cache_key]!r} -- "
                    f"must be one of {sorted(CACHE_TYPES)}"
                )
        engine_name = str(m["engine"]) if m.get("engine") else None
        server_bin = str(m["server_bin"]) if m.get("server_bin") else None
        engine_env: dict[str, str] = {}
        if engine_name is not None:
            if engine_name not in engines:
                known = ", ".join(sorted(engines)) or "(none declared)"
                raise ValueError(f"model {name!r} in {path} uses unknown engine {engine_name!r} -- known engines: {known}")
            server_bin = server_bin or engines[engine_name]["bin"]
            engine_env = engines[engine_name]["env"]
        env_vars = tuple({**engine_env, **{str(k): str(v) for k, v in (m.get("env") or {}).items()}}.items())
        models[name] = ModelConfig(
            name=name,
            gguf=m["gguf"],
            port=int(m["port"]),
            ctx_size=int(m.get("ctx_size", 8192)),
            n_gpu_layers=int(m.get("n_gpu_layers", 99)),
            cuda_visible_devices=m.get("cuda_visible_devices"),
            tensor_split=m.get("tensor_split"),
            split_mode=split_mode,
            embedding=bool(m.get("embedding", False)),
            always_on=bool(m.get("always_on", False)),
            preload=bool(m.get("preload", False)),
            idle_timeout_seconds=int(m.get("idle_timeout_seconds", 600)),
            host=str(m.get("host", "127.0.0.1")),
            temperature=(float(m["temperature"]) if "temperature" in m else None),
            top_p=(float(m["top_p"]) if "top_p" in m else None),
            top_k=(int(m["top_k"]) if "top_k" in m else None),
            min_p=(float(m["min_p"]) if "min_p" in m else None),
            repeat_penalty=(float(m["repeat_penalty"]) if "repeat_penalty" in m else None),
            jinja=bool(m.get("jinja", False)),
            parallel=int(m.get("parallel", 1)),
            n_cpu_moe=(int(m["n_cpu_moe"]) if m.get("n_cpu_moe") is not None else None),
            flash_attn=flash_attn,
            cache_type_k=m.get("cache_type_k"),
            cache_type_v=m.get("cache_type_v"),
            batch_size=(int(m["batch_size"]) if m.get("batch_size") is not None else None),
            ubatch_size=(int(m["ubatch_size"]) if m.get("ubatch_size") is not None else None),
            threads=(int(m["threads"]) if m.get("threads") is not None else None),
            extra_args=tuple(str(x) for x in (m.get("extra_args") or [])),
            server_bin=server_bin,
            env_vars=env_vars,
            engine=engine_name,
        )

    llama_server_bin = raw.get("llama_server_bin")
    if not llama_server_bin:
        raise ValueError(f"{path} is missing top-level 'llama_server_bin'")

    aliases: dict[str, str] = {}
    for alias, target in (raw.get("aliases") or {}).items():
        if alias in models:
            raise ValueError(
                f"{path}: alias {alias!r} has the same name as a declared model -- "
                "ambiguous which one a request for that name would mean"
            )
        if target not in models:
            known = ", ".join(sorted(models)) or "(none declared)"
            raise ValueError(f"{path}: alias {alias!r} points at unknown model {target!r} -- known models: {known}")
        aliases[alias] = target

    groups: dict[str, list[str]] = {}
    for group_name, members in (raw.get("groups") or {}).items():
        if group_name in models:
            raise ValueError(
                f"{path}: group {group_name!r} has the same name as a declared model -- "
                "ambiguous which one a request for that name would mean"
            )
        if group_name in aliases:
            raise ValueError(
                f"{path}: group {group_name!r} has the same name as a declared alias -- "
                "ambiguous which one a request for that name would mean"
            )
        members = list(members or [])
        if not members:
            raise ValueError(f"{path}: group {group_name!r} has no members")
        for member in members:
            if member not in models:
                known = ", ".join(sorted(models)) or "(none declared)"
                raise ValueError(
                    f"{path}: group {group_name!r} includes unknown model {member!r} -- known models: {known}"
                )
        groups[group_name] = members

    configurations: dict[str, list[str]] = {}
    configuration_aliases: dict[str, dict[str, str]] = {}
    for config_name, members in (raw.get("configurations") or {}).items():
        if isinstance(members, dict):
            overrides = {str(a): str(t) for a, t in (members.get("aliases") or {}).items()}
            members = members.get("models")
            for alias, target in overrides.items():
                if target not in models:
                    raise ValueError(
                        f"{path}: configuration {config_name!r} alias {alias!r} points at unknown model {target!r}"
                    )
                if target not in (members or []):
                    raise ValueError(
                        f"{path}: configuration {config_name!r} alias {alias!r} points at {target!r}, "
                        "which isn't one of that configuration's models"
                    )
            if overrides:
                configuration_aliases[config_name] = overrides
        members = list(members or [])
        if not members:
            raise ValueError(f"{path}: configuration {config_name!r} has no members")
        for member in members:
            if member not in models:
                known = ", ".join(sorted(models)) or "(none declared)"
                raise ValueError(
                    f"{path}: configuration {config_name!r} includes unknown model {member!r} -- known models: {known}"
                )
        configurations[config_name] = members

    active_configuration = raw.get("active_configuration")
    if configurations:
        if active_configuration is None:
            # "default" is the one name we're willing to assume without
            # being told -- anything more ambiguous than that (multiple
            # configurations, none named "default") must say explicitly
            # which one this machine should come up in.
            if "default" in configurations:
                active_configuration = "default"
            else:
                raise ValueError(
                    f"{path}: 'configurations' is set but 'active_configuration' isn't, and there's no "
                    f"configuration named 'default' to assume -- known configurations: {', '.join(sorted(configurations))}"
                )
        elif active_configuration not in configurations:
            raise ValueError(
                f"{path}: active_configuration {active_configuration!r} is not a declared configuration -- "
                f"known configurations: {', '.join(sorted(configurations))}"
            )
    elif active_configuration is not None:
        raise ValueError(f"{path}: 'active_configuration' is set but no 'configurations' are declared")

    return RouterConfig(
        listen=listen, models=models, llama_server_bin=llama_server_bin,
        aliases=aliases, groups=groups, configurations=configurations,
        active_configuration=active_configuration, configuration_aliases=configuration_aliases,
        engines=engines, raw_path=path,
    )
