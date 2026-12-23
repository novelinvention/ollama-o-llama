# ollama-o-llama

**Run llama.cpp behind the Ollama API.** ollama-o-llama is a small router that looks like Ollama to your
applications and runs your own `.gguf` files with [llama.cpp](https://github.com/ggml-org/llama.cpp)'s
`llama-server`. It starts, stops and balances the model processes for you, and gives you a web page to watch
and configure them.

![Dashboard](docs/screenshots/dashboard.png)

> **No guarantee.** This was built and tested on one setup. It is not guaranteed to work with your hardware,
> engines or configuration. **When in doubt, do not use it** — use [Ollama](https://ollama.com) instead.

## Who it is for

**This is not a replacement for Ollama.**

**If you just want to run [AmeliaProject](https://github.com/novelinvention/AmeliaProject), use
[Ollama](https://ollama.com).** It is the simpler choice, and you do not need anything here.

ollama-o-llama is for local-AI tinkerers who already run llama.cpp, Strata, Basalt or other inference engines, and
want AmeliaProject to use what they have. It saves installing and looking after a second stack: no extra engine
installs, upgrades, firewall rules or other maintenance for the sake of one application.

An engine plugs in if it takes llama-server's `-m`, `-c`, `--host` and `--port` options and answers `/health` and
`/v1/chat/completions`, either itself or through a small launcher script. The router adds other llama-server
options from your model settings, so a launcher must accept or drop those too.

**Using [Claude Code](https://claude.com/claude-code)?** Open it in this folder and type `/add-engine`. The included
skill looks at your engine, writes a launcher if one is needed, adds it to `router.yaml` and tests it with a real
request before saying it works. By hand, the same test is
`.venv/bin/python tools/engine_probe.py router.yaml MODEL`.

To connect AmeliaProject, point its `ollama.base_url` at the router, and give your models (or
[aliases](FEATURES.md)) the model names set in its `config.yaml`.

## What it does

| Area | What you get |
|---|---|
| **APIs** | Ollama (`/api/chat`, `/api/generate`, `/api/embeddings`, `/api/tags`, `/api/show`) and OpenAI (`/v1/chat/completions`, `/v1/models`) |
| **Model processes** | Starts a model when it is first asked for, unloads it when idle, keeps pinned models loaded |
| **Several GPUs** | Per-model card selection and tensor, layer or row splitting |
| **Names** | Aliases (old name → your model) and groups (one name load-balanced over several copies) |
| **Configurations** | Named sets of models for different jobs; switch the whole set with one click |
| **Engines** | Name several llama-server builds and choose one per model |
| **Config screen** | Edit all of the above in a browser; comments are kept and every save is backed up |
| **Dashboard** | Live requests and token stream, tokens per second, GPU memory, request history |
| **Remote nodes** (optional) | Register other GPU machines with one command, configure them from the router, copy models between them and run models on them |

Details: [FEATURES.md](FEATURES.md).

## Quick start

You need Linux, Python 3.11 or newer, a built `llama-server`, and at least one `.gguf` model.

```bash
git clone https://github.com/novelinvention/ollama-o-llama.git
cd ollama-o-llama
python3 -m venv .venv
.venv/bin/pip install -e .
cp router.yaml.example router.yaml      # then edit the paths
.venv/bin/python -m router.main router.yaml
```

Open `http://localhost:11435/` for the dashboard and `http://localhost:11435/config.html` for settings.
To run it as a service that starts at boot, see [INSTALL.md](INSTALL.md).

```bash
curl http://localhost:11435/api/chat -d '{"model":"chat","stream":false,"messages":[{"role":"user","content":"Hello"}]}'
```

## Screenshots

**Which models belong to which configuration, and what lands on each card**

![Overview](docs/screenshots/config-overview.png)

**Remote nodes: registered machines, their GPUs and which models each holds**

![Cluster](docs/screenshots/cluster.png)

See [CLUSTER.md](CLUSTER.md) to register and configure a node.

**One model's settings**

![Model settings](docs/screenshots/config-models.png)

## Limits to know about

- `/api/chat` forwards only the messages and `temperature`. Tool calls, `format`, `num_predict` and other
  Ollama options are **not** forwarded there; use `/v1/chat/completions` for those, which passes your request
  through unchanged.
- `num_ctx` is ignored: context size is fixed per model in `router.yaml`.
- `/api/pull` is not supported. Download model files yourself.
- Built and used on Linux with NVIDIA GPUs. GPU readings come from `nvidia-smi`; other hardware is untested.

## Security

There is no TLS and there are no user accounts. **Use it on a private network only; never expose the port to the
internet.**

| Who | What they can do |
|---|---|
| The router's own machine | Everything |
| Another computer, once you open the router to the network | Send requests to your models; see the configuration (including file paths), which models and GPUs are in use, and the remote node list |
| Another computer with the admin token | Also read recent prompts, load, unload and switch models, clear history and edit the configuration |

- By default it listens on this machine only. `listen.host: "0.0.0.0"` opens it to your network.
- To allow control from elsewhere, set `admin.token_file` ([INSTALL.md](INSTALL.md), step 6).
- The cluster token is never handed out: you type it when you add a node.
- Do not put a reverse proxy in front without its own login: requests through it look like they come from this machine.

## Documentation

- [INSTALL.md](INSTALL.md) — setup, running as a service, troubleshooting
- [FEATURES.md](FEATURES.md) — guide to every feature, with `router.yaml` examples
- [CLUSTER.md](CLUSTER.md) — remote nodes: registration, node settings, running models on them

## License

[Apache License 2.0](LICENSE). Created by **Michael Niles**; keep the [NOTICE](NOTICE) file in copies and
derived work.
