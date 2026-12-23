---
name: add-engine
description: Set up another inference engine (a llama.cpp build or fork, Strata, Basalt, vLLM or any other local server) in ollama-o-llama. Use when someone wants the router to run a model on an engine they already have.
---

# Add an engine to ollama-o-llama

Goal: an engine the person already has serves a model through the router, proven by a real request.

Nothing here is guaranteed to work with every configuration: tell the person that before you start. When in doubt
about a step or an engine, do not use it — stop and say why.

## Rules

- Use what is installed. Do not install, build, upgrade or download anything without asking first.
- Do not open firewall ports, change `listen.host`, or edit system files.
- Back up `router.yaml` before editing it (`cp router.yaml router.yaml.bak-$(date +%Y%m%d-%H%M%S)`).
- Ask before restarting the router: it unloads every model. Never stop another engine or process you did not start.
- A test loads a model. If the GPUs look busy (`nvidia-smi`), say so and ask before testing.
- Never guess an engine's options. Read its `--help` and its own documentation.

## Steps

1. **Ask** which engine, where it is, and which model file it should run. If `router.yaml` is missing, start from
   `router.yaml.example`.
2. **Find out what the engine accepts:** run `<engine> --help`. The router needs:
   - `GET /health` answering 200 once the model is ready
   - `POST /v1/chat/completions`, streaming and not (`/v1/embeddings` for an embedding model)
   - to be started as `<bin> -m MODEL -c CTX -ngl N --parallel N --host H --port P`, plus options from the model's
     settings (see `ModelConfig.command_line` in `router/models.py`)
3. **Choose how to connect it:**
   - llama.cpp and forks: point the engine's `bin` straight at `llama-server`.
   - Accepts different options: copy `launcher_template.py` (next to this file) to `engines/<name>.py`, fill in the
     marked parts and `chmod +x` it.
   - No `/health` or no OpenAI-style API: the launcher has to run a small local proxy that supplies them. Tell the
     person this is more work and what would be missing, and ask before writing it.
   - The engine only speaks its own protocol and already runs as a service: say so; the router starts and stops its
     engines itself, so adopting a running service is not supported.
4. **Add it to `router.yaml`:**
   ```yaml
   engines:
     myengine:
       bin: "/full/path/to/llama-server-or-launcher"
       description: "what it is"
       env: {}                       # variables the engine needs
   models:
     mymodel:
       engine: myengine
       gguf: "/full/path/to/model"   # a launcher may treat this as a model folder
       port: 18010                   # free, not used by another model
       ctx_size: 8192
   ```
   Remove `split_mode`, `tensor_split`, `jinja` and `extra_args` unless the engine takes them. Add the model to the
   configurations that should load it.
5. **Check:** `.venv/bin/python -m router.check router.yaml`
6. **Prove it:** `.venv/bin/python tools/engine_probe.py router.yaml mymodel`
   It starts the engine on a spare port as the router would and sends real requests. Fix what it reports and run it
   again until it says `PASS`. Do not tell the person it works before that.
7. **Put it live** (ask first): restart the router, then send one request through it to `/api/chat`.
8. **Report** what was added, where the launcher and backup are, and anything that does not work.

## Notes

- A model with `host:` set to a remote node ignores `engine`: the node picks its own `llama-server`.
- If long answers crash although short ones pass, run `python tools/long_generation_smoke.py`.
- Connecting AmeliaProject: point its `ollama.base_url` at the router and use the model names in its `config.yaml`,
  as model names or `aliases`.
