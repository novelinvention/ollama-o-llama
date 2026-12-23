# Installing

> **No guarantee** that this works with your configuration. **When in doubt, do not use it.**

## 1. Before you start

| You need | Notes |
|---|---|
| Linux | systemd if you want it to start at boot |
| Python 3.11+ | `python3 --version` |
| `llama-server` | Build [llama.cpp](https://github.com/ggml-org/llama.cpp) for your hardware (CUDA, ROCm, Vulkan or CPU) |
| Model files | `.gguf`, downloaded by you |

Check that llama.cpp works on its own first:

```bash
/path/to/llama-server -m /path/to/model.gguf --port 8099
```

## 2. Install

```bash
git clone https://github.com/novelinvention/ollama-o-llama.git
cd ollama-o-llama
./install.sh
```

`install.sh` creates `.venv`, installs the dependencies, copies `router.yaml.example` to `router.yaml` (never
overwriting yours) and installs a systemd service for your user and this folder. It asks for your password for
that last step. It does not start the service.

Without systemd:

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
cp router.yaml.example router.yaml
.venv/bin/python -m router.main router.yaml
```

## 3. Edit router.yaml

The smallest useful file:

```yaml
listen:
  host: "127.0.0.1"
  port: 11435
llama_server_bin: "/path/to/llama-server"
models:
  chat:
    gguf: "/path/to/models/your-model.gguf"
    port: 18001
    ctx_size: 8192
```

Each model needs its own free `port`. [router.yaml.example](router.yaml.example) shows the rest, and you can do
the same editing later on the config screen.

## 4. Start and check

```bash
.venv/bin/python -m router.check router.yaml
```

```bash
sudo systemctl enable --now ollama-o-llama.service
```

```bash
curl http://localhost:11435/api/tags
```

Logs:

```bash
journalctl -u ollama-o-llama.service -f
```

## 5. Point your application at it

Set its Ollama address to `http://<router>:11435`. To take over Ollama's usual address instead, stop Ollama and
set `listen.port: 11434`.

## 6. Optional: control it from another computer

Loading, unloading and switching models, reading prompts and editing the configuration work from the router's own
machine. To allow them from elsewhere, make an admin token:

```bash
openssl rand -hex 32 > ~/.router_admin_token && chmod 600 ~/.router_admin_token
```

```yaml
admin:
  token_file: /home/youruser/.router_admin_token
```

The dashboard and config screen then ask for it. Scripts send it in the `X-Admin-Token` header. With a token set,
editing the configuration needs it even on the router's own machine.

## 7. Let the config screen restart the router

The **Restart router** button runs `systemctl --user restart ollama-o-llama` unless you say otherwise. With the
system service from `install.sh`, add this to `router.yaml`:

```yaml
admin:                  # one admin: section; add to it if you already have it
  restart_command: ["sudo", "-n", "systemctl", "restart", "ollama-o-llama.service"]
```

and allow exactly that command without a password (`sudo visudo -f /etc/sudoers.d/ollama-o-llama`; check the
`systemctl` path with `command -v systemctl`):

```
youruser ALL=(root) NOPASSWD: /usr/bin/systemctl restart ollama-o-llama.service
```

Or skip this and restart by hand after saving.

## Troubleshooting

First run the setup check. It names what is missing and how to fix it (the router also logs this at startup):

```bash
.venv/bin/python -m router.check router.yaml
```

| Problem | What to check |
|---|---|
| Service will not stay up | `journalctl -u ollama-o-llama.service`. A wrong path in `router.yaml` or the unit file is the usual cause. After five failed starts run `sudo systemctl reset-failed ollama-o-llama.service` |
| You moved the folder | Fix `WorkingDirectory` and `ExecStart` in the unit file, then `daemon-reload` |
| Start is slow | Every `preload: true` model loads before the router answers. Wait; do not restart it midway. Raise `TimeoutStartSec` if systemd gives up |
| `exceeds the available context size` | Raise that model's `ctx_size` and restart |
| Model exits during startup | Run the same model with `llama-server` by hand to see its error |
| Long answers crash, short ones work | Some llama.cpp forks and builds fail only on long generations. Run `python tools/long_generation_smoke.py` after any model, build or driver change. With the KMIC P100 fork and `qwen35moe` models, set `GGML_CUDA_GDN_GATHER=0` |

## Uninstall

```bash
sudo systemctl disable --now ollama-o-llama.service
sudo rm /etc/systemd/system/ollama-o-llama.service
sudo systemctl daemon-reload
```

Then delete the folder. Your model files are not touched.
