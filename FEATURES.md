# Feature guide

## Model processes

`llama-server` holds one model per process, so the router runs one process per model. A model starts on its first
request and is stopped after `idle_timeout_seconds` without use.

| Setting | Effect |
|---|---|
| `preload: true` | Load when the router starts |
| `always_on: true` or pinned | Never unloaded for being idle |
| `idle_timeout_seconds` | Default 600 |

The router does not work out whether models fit in GPU memory. Plan that with configurations; the config
screen warns when two models in a set share a card and one spans several.

Pin, unpin and unload from the dashboard, or `POST /router/models/{name}/pin`, `unpin`, `unload`.

## Model settings

`gguf`, `port`, `ctx_size`, `n_gpu_layers`, `cuda_visible_devices`, `tensor_split`, `split_mode`, `parallel`,
`n_cpu_moe`, `flash_attn`, `cache_type_k`, `cache_type_v`, `batch_size`, `ubatch_size`, `threads`,
`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `embedding`, `jinja`, `env`, and `extra_args` (any
other llama-server flag).

A model given more than one card uses the tensor split unless you set `split_mode` (some architectures do not
support it; use `layer`).

`parallel` defaults to 1, so `ctx_size` is what a single request gets. Sampling settings here are defaults; a
request's `temperature` overrides them.

## Aliases

```yaml
aliases:
  nomic-embed-text: embed
```

Your application keeps asking for the old name.

## Groups (load balancing)

```yaml
groups:
  worker: [worker-a, worker-b]
```

A request for `worker` goes to the member with the fewest requests in progress. A member that has been busy for
a long time while its GPU sits idle is treated as stuck and skipped.

## Configurations

```yaml
configurations:
  default: [chat, embed]
  coding: [coder, embed]
active_configuration: default
```

Each is the whole set of models that should be loaded for a job. Switching unloads the rest and loads these:
use the dashboard menu, the config screen, or `POST /router/configurations/{name}/activate`. A configuration can
also repoint names while it is active:

```yaml
  coding:
    models: [coder, embed]
    aliases: {chat: coder}
```

## Engines

```yaml
engines:
  stock:
    bin: /opt/llama.cpp/build/bin/llama-server
  experimental:
    bin: /opt/llama.cpp-fork/build/bin/llama-server
    env: {GGML_CUDA_GRAPHS: "1"}
models:
  chat:
    engine: experimental
```

A model without `engine` uses `llama_server_bin`.

To add an engine, type `/add-engine` in [Claude Code](https://claude.com/claude-code) from this folder, or follow
[the same steps by hand](.claude/skills/add-engine/SKILL.md). Test a model on its engine without touching the
running router:

```bash
.venv/bin/python tools/engine_probe.py router.yaml MODEL
```

## Config screen (`/config.html`)

| Tab | What it does |
|---|---|
| Overview | Tick which models belong to which configuration; see what each puts on each card |
| Configurations | Create, edit, switch, choose the startup one |
| Models | Every setting of a model; add, duplicate, delete |
| Engines | Name llama-server builds and test them |
| Cards | What each GPU holds in each configuration |

![Configurations](docs/screenshots/config-configurations.png)

![Engines](docs/screenshots/config-engines.png)

![Cards](docs/screenshots/config-cards.png)

Saves keep your comments, are checked by the router's own loader first, and leave `router.yaml.bak-<time>`
(30 kept). The running router uses the new file after **Restart router**; **Switch to it now** changes the
active configuration without a restart.

Because an engine path can run any program, writing is allowed only from the router's own machine. To edit from
elsewhere:

```yaml
admin:
  token_file: /path/to/token
```

## Dashboard (`/`)

From another computer, prompts and model controls need the admin token. Loaded models with pin and unload controls, GPU memory, a live view of each request's tokens, tokens per second,
errors, and configuration switching. Request history is kept in memory and in `logs/telemetry.jsonl` (rotated,
about 60 MB at most). **Both contain your prompts.** Clear them from the dashboard or
`POST /router/logs/purge`.

## Monitoring

`GET /router/status`, `/router/models`, `/router/groups`, `/router/requests`, and `/router/metrics`
(Prometheus format).

## Temperature protection (optional)

```yaml
thermal:
  warn_c: 80
  critical_c: 87
  resume_c: 75
```

A group prefers cooler cards and skips one that is critical.

## Using more than one machine

See [CLUSTER.md](CLUSTER.md).
