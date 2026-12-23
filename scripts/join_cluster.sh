#!/usr/bin/env bash
# Join this machine to an ollama-o-llama cluster. Run as root on the node:
#
#   curl -fsS http://MASTER:11435/cluster/join.sh | sudo bash
#
# The master's address is filled in when you download it from the master, and
# you are asked for the token (or set CLUSTER_TOKEN). Add --parent URL to override.
#
# Installs the node agent (downloaded from the master, so no git/credentials
# needed), starts it as a systemd service, and confirms the master sees it.
# Safe to re-run: it updates the agent and restarts it. After joining, the master
# can push new agent versions and settings by itself (see CLUSTER.md).
set -euo pipefail

PARENT="__MASTER_URL__"; MODELS_DIR="/srv/models"; NODE_ID="$(hostname)"; PORT=18500
INSTALL_DIR="/opt/ollama-o-llama-agent"; RUN_USER="${SUDO_USER:-root}"; BUILD_LLAMA=0

usage() { echo "Usage: curl -fsS MASTER/cluster/join.sh | sudo bash   (or: sudo bash join_cluster.sh [options])"
  echo "Options: --parent URL (required)  --models-dir DIR ($MODELS_DIR)  --node-id NAME ($NODE_ID)"
  echo "         --port N ($PORT)  --user NAME ($RUN_USER)  --build-llama (also build the KMIC llama.cpp; ~25 min)"; exit "${1:-0}"; }
while [ $# -gt 0 ]; do case "$1" in
  --parent) PARENT="${2%/}"; shift 2;;  --models-dir) MODELS_DIR="$2"; shift 2;;
  --node-id) NODE_ID="$2"; shift 2;;    --port) PORT="$2"; shift 2;;
  --user) RUN_USER="$2"; shift 2;;      --build-llama) BUILD_LLAMA=1; shift;;
  -h|--help) usage 0;;                  *) echo "unknown option: $1" >&2; usage 1;; esac; done

say() { printf '\n==> %s\n' "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

if [ "$(id -u)" != 0 ]; then
  # Saved to a file: re-run ourselves under sudo. Piped from curl we have no file to re-run.
  [ -f "$0" ] && command -v sudo >/dev/null && exec sudo -E bash "$0" "$@"
  die "must run as root. Use:  curl -fsS $PARENT/cluster/join.sh | sudo bash"
fi
case "$PARENT" in __MASTER*|"") die "master address unknown: pass --parent http://MASTER:11435";; esac
TOKEN="${CLUSTER_TOKEN:-__CLUSTER_TOKEN__}"
case "$TOKEN" in __CLUSTER*) TOKEN="";; esac   # placeholder left unfilled: ask instead
if [ -z "$TOKEN" ] && [ -r /dev/tty ]; then
  printf 'Cluster token (contents of ~/.cluster_token on the master): ' >/dev/tty; read -rs TOKEN </dev/tty; echo >/dev/tty; fi
[ -n "$TOKEN" ] || die "no token: set CLUSTER_TOKEN=... or run from a terminal to be asked"
id "$RUN_USER" >/dev/null 2>&1 || die "user $RUN_USER does not exist"
command -v curl >/dev/null || { say "installing curl"; apt-get update -qq && apt-get install -y -qq curl; }
command -v systemctl >/dev/null || die "systemd is required"

say "Checking the master at $PARENT"
code=$(curl -s -o /dev/null -w '%{http_code}' -H "X-Cluster-Token: $TOKEN" "$PARENT/cluster/agent.tar.gz" || true)
case "$code" in 200) ;; 401) die "master rejected the token";; 000) die "cannot reach $PARENT (firewall? wrong address?)";;
  *) die "master answered HTTP $code (is the cluster enabled in its router.yaml?)";; esac

say "Checking Python (need 3.11+)"
PY=""; for c in python3.12 python3.11 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3,11))' 2>/dev/null; then PY="$c"; break; fi; done
if [ -z "$PY" ]; then
  say "installing Python 3.11"; apt-get update -qq && apt-get install -y -qq python3.11 python3.11-venv || die "could not install Python 3.11+"
  PY=python3.11
fi
"$PY" -m venv --help >/dev/null 2>&1 || { apt-get install -y -qq "${PY}-venv" || apt-get install -y -qq python3-venv; }

say "Installing the agent into $INSTALL_DIR"
mkdir -p "$INSTALL_DIR/releases" "$MODELS_DIR"
# Releases live side by side (releases/<version>); `current` points at the live one.
# The master can push new versions; the agent then switches `current` itself.
TMP_REL="$(mktemp -d "$INSTALL_DIR/releases/.join.XXXXXX")"
curl -fsS -H "X-Cluster-Token: $TOKEN" "$PARENT/cluster/agent.tar.gz" | tar -xz -C "$TMP_REL"
VER="$(cat "$TMP_REL/VERSION")"; [ -n "$VER" ] || die "bundle from the master has no VERSION"
rm -rf "$INSTALL_DIR/releases/$VER"; mv "$TMP_REL" "$INSTALL_DIR/releases/$VER"
[ -x "$INSTALL_DIR/venv/bin/python" ] || "$PY" -m venv "$INSTALL_DIR/venv"
"$INSTALL_DIR/venv/bin/pip" install -q --upgrade pip
"$INSTALL_DIR/venv/bin/pip" install -q -r "$INSTALL_DIR/releases/$VER/requirements.txt"
[ -L "$INSTALL_DIR/current" ] && ln -sfn "$(readlink "$INSTALL_DIR/current")" "$INSTALL_DIR/previous"
ln -sfn "$INSTALL_DIR/releases/$VER" "$INSTALL_DIR/current"
echo 0 > "$INSTALL_DIR/boot_failures"; rm -f "$INSTALL_DIR/bad_versions"
chown -R "$RUN_USER": "$INSTALL_DIR"; chown "$RUN_USER": "$MODELS_DIR" 2>/dev/null || true
umask 077; printf '%s\n' "$TOKEN" > "$INSTALL_DIR/token"; chown "$RUN_USER": "$INSTALL_DIR/token"; chmod 600 "$INSTALL_DIR/token"; umask 022

# The launcher is root-owned and OUTSIDE the agent's own directory, so an agent
# update can never replace it. If a new release fails to start 3 times in a row,
# it flips `current` back to `previous` and remembers the bad version.
LAUNCHER=/usr/local/sbin/ollama-o-llama-agent-launcher
cat > "$LAUNCHER" <<'LAUNCH'
#!/usr/bin/env bash
D="${AGENT_HOME:?AGENT_HOME not set}"
n=$(cat "$D/boot_failures" 2>/dev/null || echo 0)
if [ "$n" -ge 3 ] && [ -L "$D/previous" ]; then
  basename "$(readlink "$D/current")" >> "$D/bad_versions"
  ln -sfn "$(readlink "$D/previous")" "$D/current"
  echo 0 > "$D/boot_failures"
  echo "agent: new release failed to start; rolled back to $(basename "$(readlink "$D/current")")" >&2
else
  echo $((n + 1)) > "$D/boot_failures"
fi
cd "$D/current" && exec "$D/venv/bin/python" -m router.cluster.agent "$@"
LAUNCH
chmod 755 "$LAUNCHER"; chown root:root "$LAUNCHER"

say "Creating the systemd service"
cat > /etc/systemd/system/ollama-o-llama-agent.service <<UNIT
[Unit]
Description=ollama-o-llama cluster node agent
After=network-online.target
Wants=network-online.target

[Service]
User=$RUN_USER
WorkingDirectory=$INSTALL_DIR
Environment=AGENT_HOME=$INSTALL_DIR
ExecStart=$LAUNCHER --parent $PARENT --models-dir $MODELS_DIR --node-id $NODE_ID --port $PORT --token-file $INSTALL_DIR/token
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload; systemctl enable ollama-o-llama-agent.service >/dev/null 2>&1; systemctl restart ollama-o-llama-agent.service

command -v nvidia-smi >/dev/null || echo "WARNING: nvidia-smi not found; the node will register but report no GPUs."
if command -v ufw >/dev/null && ufw status 2>/dev/null | grep -q "Status: active"; then
  echo "NOTE: ufw is active. The master must reach port $PORT, e.g.: ufw allow from <master-ip> to any port $PORT proto tcp"; fi

say "Waiting for the master to see this node"
state=""
for _ in $(seq 1 30); do
  state=$(curl -fsS "$PARENT/cluster/nodes" 2>/dev/null | "$PY" -c "
import sys, json
n = [x for x in json.load(sys.stdin)['nodes'] if x['node_id'] == '$NODE_ID']
print(n[0]['state'] if n else '')" 2>/dev/null || true)
  [ "$state" = online ] && break; sleep 2; done
if [ "$state" = online ]; then echo "OK: node '$NODE_ID' is online in the cluster."
else echo "Registered state: '${state:-not seen}'. If 'pending', the master can't reach port $PORT here (firewall?)."
     echo "Logs: journalctl -u ollama-o-llama-agent -n 30"; fi

if [ "$BUILD_LLAMA" = 1 ]; then
  CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.' || true)
  [ -n "$CC" ] || die "no GPU found to build for"
  say "Building the KMIC llama.cpp for sm_$CC"
  [ "$CC" = 60 ] || echo "NOTE: the fork's Pascal tuning only applies to sm_60 (P100); sm_$CC gets the stock code paths."
  command -v nvcc >/dev/null || die "nvcc (CUDA toolkit 12.x) not found; install it first"
  apt-get install -y -qq git cmake build-essential
  sudo -u "$RUN_USER" CC="$CC" bash -c '
    set -e; cd ~; [ -d llama.cpp-kmic ] || git clone -b p100-optimizations https://github.com/Kmic-68/llama.cpp llama.cpp-kmic
    cd llama.cpp-kmic; cmake -B build-opt -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CC -DGGML_CUDA_NCCL=OFF -DCMAKE_BUILD_TYPE=Release
    cmake --build build-opt --config Release -j"$(nproc)" --target llama-server'
  echo "llama-server: $(getent passwd "$RUN_USER" | cut -d: -f6)/llama.cpp-kmic/build-opt/bin/llama-server"
fi
