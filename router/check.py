"""Setup check: say what is missing or forgotten, and how to fix it.

    python -m router.check [router.yaml]

The router also runs this at startup and logs anything it finds. It only reads; it changes nothing.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import yaml

from router.models import load_router_config

LOCAL = {"127.0.0.1", "localhost", "::1", "0.0.0.0", ""}
SYSTEM_UNIT = Path("/etc/systemd/system/ollama-o-llama.service")


def _runnable(path: str) -> bool:
    return Path(path).is_file() and os.access(path, os.X_OK)


def _port_busy(host: str, port: int) -> bool:
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError:
            return True
    return False


def _gpu_count() -> int | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return sum(1 for line in out.stdout.splitlines() if line.startswith("GPU ")) if out.returncode == 0 else None


def check(path: str | Path) -> list[tuple[str, str, str]]:
    """Each finding is (level, what is wrong, how to fix it); level is "error", "warn" or "note"."""
    path = Path(path)
    found: list[tuple[str, str, str]] = []

    def add(level: str, what: str, fix: str) -> None:
        found.append((level, what, fix))

    if not path.is_file():
        add("error", f"there is no {path}", "copy router.yaml.example to router.yaml and edit the paths")
        return found
    try:
        cfg = load_router_config(path)
        raw = yaml.safe_load(path.read_text()) or {}
    except Exception as e:  # noqa: BLE001 -- whatever is wrong, say it in one line
        add("error", f"{path} cannot be read: {e}", "fix that line; router.yaml.example shows the expected shape")
        return found

    local = {n: m for n, m in cfg.models.items() if m.host in LOCAL}
    for binary in sorted({m.server_bin or cfg.llama_server_bin for m in local.values()}):
        if not _runnable(binary):
            add("error", f"llama-server is not at {binary}",
                "build llama.cpp, then set llama_server_bin (or the engine's bin) to the llama-server file")
    for name, m in local.items():
        if not Path(m.gguf).is_file():
            add("error", f"model '{name}': no file at {m.gguf}", "download the .gguf, or correct its gguf: path")

    host, port = cfg.listen.host, cfg.listen.port
    if host in ("127.0.0.1", "localhost", "::1"):
        add("note", "other computers cannot connect (listen.host is this machine only)",
            'to open it to your network set listen.host: "0.0.0.0" (there is no login: private networks only)')
    if port != 11434:
        add("note", f"listening on port {port}; Ollama programs look for 11434 unless told otherwise",
            f"point your programs at port {port}, or set listen.port: 11434 and stop Ollama")
    if _port_busy(host, port):
        add("warn", f"port {port} is already in use",
            "stop whatever holds it (Ollama, or this router already running), or change listen.port")

    gpus = _gpu_count()
    wanted = {int(d) for m in local.values() for d in str(m.cuda_visible_devices or "").split(",") if d.strip().isdigit()}
    if gpus is None and wanted:
        add("warn", "nvidia-smi does not work, but models are assigned to GPUs",
            'install the NVIDIA driver, or set cuda_visible_devices: "" and n_gpu_layers: 0 to use the CPU')
    elif gpus is not None and any(i >= gpus for i in wanted):
        add("error", f"models use GPU {max(wanted)}, but this machine has {gpus} (numbered from 0)",
            "change cuda_visible_devices to match the cards here")

    for name, m in local.items():
        binary = m.server_bin or cfg.llama_server_bin
        env = {**os.environ, **dict(m.env_vars)}
        if "kmic" in binary.lower() and env.get("GGML_CUDA_GDN_GATHER") != "0":
            add("warn", f"model '{name}' uses a KMIC build without GGML_CUDA_GDN_GATHER=0; "
                        "qwen35moe models then crash on long answers",
                'add env: {GGML_CUDA_GDN_GATHER: "0"} to the model or engine, or set it in the service file')
            break

    cluster = raw.get("cluster") or {}
    if cluster and cluster.get("enabled", True):
        token = cluster.get("token_file")
        if token and not Path(str(token)).expanduser().is_file():
            add("error", f"the cluster token file {token} does not exist",
                f"openssl rand -hex 32 > {token} && chmod 600 {token}")
        elif not token and not os.environ.get("CLUSTER_TOKEN"):
            add("error", "the cluster is on but has no token", "set cluster.token_file in router.yaml")
        if host in ("127.0.0.1", "localhost", "::1"):
            add("error", "the cluster is on, but nodes cannot reach a router that listens on this machine only",
                'set listen.host: "0.0.0.0"')
    elif any(m.host not in LOCAL for m in cfg.models.values()):
        add("error", "a model has a remote host:, but there is no cluster: section", "see CLUSTER.md, step 1")

    if SYSTEM_UNIT.is_file() and not (raw.get("admin") or {}).get("restart_command"):
        add("note", "the config screen's Restart button will not restart a system service",
            "set admin.restart_command (INSTALL.md, step 7)")
    return found


def render(found: list[tuple[str, str, str]]) -> str:
    return "\n".join(f"{level.upper():5}  {what}\n       fix: {fix}" for level, what, fix in found)


def main() -> None:
    found = check(sys.argv[1] if len(sys.argv) > 1 else "router.yaml")
    print(render(found) if found else "No problems found.")
    sys.exit(1 if any(level == "error" for level, _, _ in found) else 0)


if __name__ == "__main__":
    main()
