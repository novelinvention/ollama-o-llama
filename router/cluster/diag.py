"""Read-only diagnostics for a cluster node, so the master (and whoever drives it)
can see what a node actually has -- OS, GPUs and driver, listening ports,
containers, services, where llama-server / ollama live, what is running --
without anyone logging in to run commands.

Deliberately NOT a remote shell. `run_readonly` only runs a fixed list of
inspection programs, with no shell, with arguments checked per program, a time
limit and an output cap, and it refuses paths that look like secrets. A leaked
cluster token therefore cannot be turned into command execution through here.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

from router.cluster.llama_host import external_servers

OUTPUT_CAP = 64 * 1024
TIMEOUT_S = 15

_SECRET = re.compile(r"(\.ssh|token|shadow|id_rsa|id_ed25519|\.env|credential|secret|passwd-|\.gnupg|\.netrc|\.aws|\.kube)", re.I)
_NVSMI_SAFE = re.compile(r"^(-L|-q|-x|-i|\d+|topo|-m|--query-gpu=[\w.,]+|--query-compute-apps=[\w.,]+|--format=[\w,]+)$")
_FIND_BAD = {"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls"}
_PATH_CMDS = {"cat", "head", "tail", "ls", "stat", "wc", "file"}
_SIMPLE = {"ps", "ss", "df", "free", "lsblk", "uname", "lscpu", "lspci", "uptime", "hostname", "whoami", "id",
           "which", "getconf", "date"}
_DOCKER_OK = {"ps", "images", "info", "version", "inspect", "logs", "top", "stats"}
_SYSTEMCTL_OK = {"status", "list-units", "list-unit-files", "cat", "show", "is-active", "is-enabled", "list-timers"}
_OLLAMA_OK = {"list", "ps", "--version", "-v", "show"}
_IP_OK = {"addr", "a", "route", "r", "link", "l", "show", "-br", "-4", "-s", "-c"}


def check_command(cmd: list[str]) -> None:
    """Raise ValueError unless `cmd` is an allowed read-only inspection."""
    if not cmd or not all(isinstance(c, str) and "\x00" not in c for c in cmd):
        raise ValueError("command must be a list of strings")
    prog, args = cmd[0], cmd[1:]
    if "/" in prog:
        raise ValueError("give the program name only (no path)")
    if prog in _SIMPLE:
        pass
    elif prog == "nvidia-smi":
        if not all(_NVSMI_SAFE.match(a) for a in args):
            raise ValueError("nvidia-smi: only query/list options are allowed")
    elif prog == "docker":
        if not args or args[0] not in _DOCKER_OK:
            raise ValueError(f"docker: only {sorted(_DOCKER_OK)} are allowed")
    elif prog == "systemctl":
        flags = [a for a in args if a.startswith("-")]
        subs = [a for a in args if not a.startswith("-")]
        if not subs or subs[0] not in _SYSTEMCTL_OK or any(f not in ("--no-pager", "--all", "--user", "-a", "-l", "--type=service", "-t", "--no-legend", "-p") for f in flags):
            raise ValueError(f"systemctl: only {sorted(_SYSTEMCTL_OK)} are allowed")
    elif prog == "journalctl":
        if any(a in ("--vacuum-size", "--vacuum-time", "--rotate", "--flush", "--sync") or a.startswith("--vacuum") for a in args):
            raise ValueError("journalctl: read-only options only")
    elif prog == "ollama":
        if not args or args[0] not in _OLLAMA_OK:
            raise ValueError(f"ollama: only {sorted(_OLLAMA_OK)} are allowed")
    elif prog == "ip":
        if not args or not all(a in _IP_OK for a in args):
            raise ValueError("ip: only addr/route/link listing is allowed")
    elif prog == "find":
        if any(a in _FIND_BAD for a in args):
            raise ValueError("find: actions that run or change anything are not allowed")
    elif prog not in _PATH_CMDS:
        raise ValueError(f"{prog!r} is not an allowed diagnostic program")
    if prog in _PATH_CMDS or prog == "find":
        for a in args:
            if not a.startswith("-") and _SECRET.search(a):
                raise ValueError(f"refusing path that looks like a secret: {a!r}")


def run_readonly(cmd: list[str], cwd: str | None = None) -> dict:
    check_command(cmd)
    if shutil.which(cmd[0]) is None:
        return {"cmd": cmd, "found": False, "stdout": "", "stderr": f"{cmd[0]}: not installed", "returncode": 127}
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S, cwd=cwd, stdin=subprocess.DEVNULL)
        return {"cmd": cmd, "found": True, "stdout": p.stdout[:OUTPUT_CAP], "stderr": p.stderr[:4096], "returncode": p.returncode,
                "truncated": len(p.stdout) > OUTPUT_CAP}
    except subprocess.TimeoutExpired:
        return {"cmd": cmd, "found": True, "stdout": "", "stderr": f"timed out after {TIMEOUT_S}s", "returncode": -1}


def find_files(names: list[str], roots: list[Path] | None = None, max_depth: int = 7, budget_s: float = 12.0) -> list[str]:
    """Where files with these exact names live (e.g. llama-server, ollama). Looks in the
    usual install places, bounded in depth and time, skipping caches and virtual filesystems."""
    home = Path.home()
    roots = roots or [home, Path("/opt"), Path("/usr/local"), Path("/srv"), Path("/mnt"), Path("/data"), Path("/usr/bin")]
    skip = {".cache", "node_modules", ".git", "proc", "sys", "dev", "__pycache__", ".local", "venv", ".venv", "site-packages"}
    wanted, hits, end = set(names), [], time.time() + budget_s
    for root in roots:
        if not root.is_dir():
            continue
        base_depth = len(root.parts)
        for dirpath, dirs, files in os.walk(root, followlinks=False):
            if time.time() > end:
                return hits
            if len(Path(dirpath).parts) - base_depth >= max_depth:
                dirs[:] = []
            dirs[:] = [d for d in dirs if d not in skip]
            for f in files:
                if f in wanted:
                    hits.append(os.path.join(dirpath, f))
    return hits


def listening_ports() -> list[dict]:
    r = run_readonly(["ss", "-ltnpH"])
    out = []
    for line in r["stdout"].splitlines():
        parts = line.split()
        if len(parts) >= 4:
            proc = re.search(r'users:\(\("([^"]+)",pid=(\d+)', line)
            out.append({"local": parts[3], "process": proc.group(1) if proc else None, "pid": int(proc.group(2)) if proc else None})
    return out


def snapshot(models_dir: Path | None = None) -> dict:
    """One structured report of what this node is and has."""
    def sh(*cmd: str) -> str:
        return run_readonly(list(cmd))["stdout"].strip()

    osr = {}
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                osr[k] = v.strip('"')
    except OSError:
        pass
    mem = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines()[:3]:
            k, v = line.split(":")
            mem[k] = int(v.split()[0]) * 1024
    except (OSError, ValueError):
        pass
    tools = {t: shutil.which(t) for t in ("git", "cmake", "nvcc", "gcc", "g++", "make", "docker", "ollama", "llama-server", "python3", "curl", "sudo")}
    smi = sh("nvidia-smi")
    cuda = re.search(r"CUDA Version:\s*([\d.]+)", smi)
    driver = re.search(r"Driver Version:\s*([\d.]+)", smi)
    gpus = sh("nvidia-smi", "--query-gpu=index,name,compute_cap,memory.total,temperature.gpu", "--format=csv,noheader")
    units = [l for l in sh("systemctl", "list-units", "--type=service", "--all", "--no-legend", "--no-pager").splitlines()
             if re.search(r"llama|ollama|cluster|agent", l, re.I)]
    docker = run_readonly(["docker", "ps", "--format", "{{.Names}}\t{{.Image}}\t{{.Ports}}"])
    return {
        "hostname": sh("hostname"), "user": sh("id"), "os": osr.get("PRETTY_NAME"), "kernel": sh("uname", "-r"),
        "cpus": os.cpu_count(), "memory": mem, "uptime": sh("uptime"),
        "nvidia": {"driver": driver.group(1) if driver else None, "cuda": cuda.group(1) if cuda else None, "gpus": gpus.splitlines()},
        "tools": tools,
        "models_dir": str(models_dir) if models_dir else None,
        "disk": {p: dict(zip(("total", "used", "free"), shutil.disk_usage(p))) for p in {"/", str(models_dir or "/")} if os.path.exists(p)},
        "listening": listening_ports(),
        "llama_server_processes": external_servers(),
        "ollama_processes": [l for l in sh("ps", "-eo", "pid,user,args").splitlines() if re.search(r"\bollama\b", l)],
        "systemd_units": units,
        "docker": {"available": docker["found"] and docker["returncode"] == 0,
                   "containers": docker["stdout"].splitlines() if docker["returncode"] == 0 else [], "note": docker["stderr"][:200]},
    }


def probe_local(url: str, timeout: float = 5.0) -> dict:
    """GET a URL on THIS machine (loopback or its own address), e.g. a model server's
    /health or Ollama's /api/tags. Nothing else can be reached through it."""
    import httpx
    host = urlparse(url).hostname or ""
    own = {"127.0.0.1", "localhost", "::1", os.uname().nodename}
    try:
        import socket
        own |= set(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    if urlparse(url).scheme not in ("http", "https") or host not in own:
        raise ValueError("probe only reaches this machine's own addresses")
    try:
        r = httpx.get(url, timeout=timeout)
        return {"url": url, "status": r.status_code, "body": r.text[:4096]}
    except httpx.HTTPError as e:
        return {"url": url, "status": None, "error": f"{type(e).__name__}: {e}"}
