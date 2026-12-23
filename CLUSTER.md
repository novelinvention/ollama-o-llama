# Remote nodes (the cluster)

Other machines with GPUs can register with your router. The router (the **master**) then sees their GPUs, disks
and model files, copies models between machines, starts `llama-server` on them and sends requests to it. Your
applications still talk only to the master.

![Cluster page](docs/screenshots/cluster.png)

```
 your apps ──> master (router, :11435) ──> node agent (:18500)   starts and stops llama-server
                        └──────────────> llama-server on the node (the model's own port)
```

> **Private networks only.** There is no TLS, so the cluster token crosses the network unencrypted, and a node's
> `llama-server` listens on the network with no password.

## 1. Set up the master

Make a token:

```bash
openssl rand -hex 32 > ~/.cluster_token
chmod 600 ~/.cluster_token
```

Add to `router.yaml`, then restart the router:

```yaml
listen:
  host: "0.0.0.0"              # nodes must be able to reach the router
  port: 11435
cluster:
  token_file: ~/.cluster_token
  probe_interval_s: 15         # how often the master checks each node
  offline_after: 3             # missed checks before a node is offline
  stale_after_s: 120           # or this long without a check-in
```

## 2. Register a node

A node needs Linux with systemd, Python 3.11+, its GPU driver, and a `llama-server` (or build one, below). It
must reach the master's port, and **the master must reach the node** on port 18500 and on each model's port.

Open `http://MASTER:11435/cluster.html`, fill in **Add a node**, and run the command it shows on the new machine.
It is this, and it asks you for the token (the contents of `~/.cluster_token` on the master):

```bash
curl -fsS http://MASTER:11435/cluster/join.sh | sudo bash -s -- --parent http://MASTER:11435 --models-dir /srv/models
```

| Option | Meaning | Default |
|---|---|---|
| `--parent` | Master's address | the address you downloaded from |
| `--models-dir` | Folder holding the node's `.gguf` files | `/srv/models` |
| `--node-id` | Node name (letters, digits, `-` `_` `.`) | hostname |
| `--port` | Agent port | 18500 |
| `--user` | Account the agent runs as | the user running sudo |
| `--build-llama` | Also build the KMIC llama.cpp (needs CUDA 12.x, about 25 minutes) | off |

The script checks the token, installs the agent in `/opt/ollama-o-llama-agent`, creates the
`ollama-o-llama-agent` service and waits until the master reports the node `online`. Running it again updates
the agent.

With a firewall on the node, allow the master, for example:

```bash
sudo ufw allow from MASTER_IP to any port 18500 proto tcp
```

### Registering by hand

```bash
python -m router.cluster.agent --parent http://MASTER:11435 --models-dir /srv/models --token-file ~/.cluster_token
```

Also: `--node-id`, `--port`, `--host`, `--interval` (check-in seconds, 30), `--reserve-gb` (20), and
`--advertise-url` if the master cannot reach the node at the address its check-in comes from.
[agent.service.example](agent.service.example) is a unit file for this. A hand-started agent does not
self-update.

### How registration works

The agent checks in every 30 seconds with its GPUs, disk space and model files. Start order does not matter, and
after a master restart nodes reappear by themselves.

| State | Meaning |
|---|---|
| `pending` | Checked in, but the master cannot reach it yet (usually a firewall) |
| `online` | Usable |
| `suspect` | Missed a check |
| `offline` | Missed `offline_after` checks, or silent for `stale_after_s` |

To remove a node, stop its service first (otherwise it registers again), then forget it:

```bash
sudo systemctl disable --now ollama-o-llama-agent
```

```bash
curl -X DELETE -H "X-Cluster-Token: $(cat ~/.cluster_token)" http://MASTER:11435/cluster/nodes/NODE_NAME
```

## 3. Configure a node

Each node keeps its own settings in `.agent_config.json` in its models folder. Change them from the master:

```bash
curl -X POST http://MASTER:11435/cluster/nodes/NODE_NAME/config \
  -H "X-Cluster-Token: $(cat ~/.cluster_token)" -H "Content-Type: application/json" \
  -d '{"llama_server_bin": "/opt/llama.cpp/build/bin/llama-server"}'
```

| Setting | Use |
|---|---|
| `llama_server_bin` | Where `llama-server` is, if not found by itself (file must be named `llama-server`) |
| `extra_model_dirs` | More folders models may be loaded from |
| `llama_env` | That node's environment: `CUDA_VISIBLE_DEVICES`, `GGML_CUDA_P2P`, `GGML_CUDA_FORCE_MMQ`, `GGML_CUDA_NO_PINNED`, `GGML_CUDA_GRAPHS_PRE_VOLTA`, `LLAMA_SPEC_SAMPLE_TEMP`, `LLAMA_SPEC_DRAFT_TOPK` |
| `no_tensor_split_gpus` | GPU numbers that must never be paired in a tensor split |

The node uses the `llama-server` it finds: your `llama_server_bin`, its own KMIC builds, `~/llama.cpp`, one on
`PATH`, or one already running. To have it build one:

```bash
curl -X POST -H "X-Cluster-Token: $(cat ~/.cluster_token)" http://MASTER:11435/cluster/nodes/NODE_NAME/build-llama
```

Settings the master sends to all nodes live in its `router.yaml`:

```yaml
cluster:
  agent:
    reserve_gb: 30             # free space an agent leaves after a copy
    checkin_interval_s: 30
    auto_update: true          # nodes take the master's agent version
    nodes:
      rack2: {reserve_gb: 80}  # one node only
```

## 4. Run a model on a node

Give the model the node's address as `host`. Take the address from the node's `agent_url` in
`GET /cluster/nodes`.

```yaml
models:
  remote-chat:
    host: 192.0.2.20                      # the node
    port: 18101                           # open this port to the master
    gguf: /srv/models/chat-model.gguf     # path ON THE NODE
    ctx_size: 32768
    cuda_visible_devices: "0,1"           # the node's GPU numbers
    split_mode: layer
```

It starts on the node when first requested, and is unloaded like a local model. Clients just ask for
`remote-chat`. The same fields can be set on the config screen (Models tab, **Host**).

Differences from a local model:

- `engine`, `server_bin` and `llama_server_bin` are **not** used: the node picks its own binary.
- Only the environment variables listed under `llama_env` above reach the node. Others (for example
  `GGML_CUDA_GDN_GATHER`) cannot be set there.
- The `.gguf` must be in the node's models folder or one of its `extra_model_dirs`.
- A node whose GPU is at the critical temperature refuses new work.

## Automatic distribution

Optional, off until you list models. In `router.yaml`:

```yaml
cluster:
  token_file: ~/.cluster_token
  sync:
    models: ["big-model/*.gguf", "small-model/*.gguf"]   # patterns, most important first
    nodes: all            # or a list of node names
    reserve_gb: 50        # a copy only starts if this much stays free afterwards
    interval_s: 60
```

Every `interval_s` the master looks at each online node and starts **one** copy of
the first wanted model it lacks, from a peer that has it. It skips any model that
would not fit with `reserve_gb` left, waits while a copy is already running on
that node, and retries a failed copy only after `retry_after_s` (600). It never
deletes anything. `GET /cluster/sync` shows each node's progress, what is
waiting, and what was skipped for lack of space; `POST /cluster/sync/run` (token)
runs a pass now.

## Automatic pruning of idle models

Optional, off unless `prune:` names its nodes. Each agent records when a model
file was last **in use** (a process such as `llama-server` has it open) and
reports it with every check-in; a file's idle clock starts when the agent first
sees it, so nothing is "idle" on day one. The master then deletes long-idle models:

```yaml
cluster:
  prune:
    nodes: [rack2, rack3]        # required; "all" for every node. List the nodes you want kept tidy
    idle_days: 30
    min_other_copies: 1          # other ONLINE nodes that must still hold the file
    only_when_free_below_gb: 200 # optional: prune only a node that is short on space, oldest first
    keep: ["important/*.gguf"]   # never pruned
    dry_run: true                # report only; set false to really delete
```

A file is deleted only if **all** of these hold, re-checked right before each delete:
the node is in scope; nothing has it open and no peer is copying from it; another
online node still holds a copy (so the cluster never loses its last one); and it is
not a `sync` model or a `keep` pattern (sync would only copy it back). Start with
`dry_run: true` and read `GET /cluster/prune`; `POST /cluster/prune/run` (token)
runs a pass now, with `{"dry_run": true}` to preview.

**Limit:** "in use" is only visible for processes the agent's user can inspect, so
run the agent as the same user as `llama-server` on that node (the join script
does by default). Use of a model by something on *this* master box is seen by
this machine's own agent in the same way.

## Updating nodes from the master

The master is the source of truth for the agent's code. Every node reports the
version it runs (a hash of the agent files); on each check-in the master replies
with the version it wants and any settings, and the node catches up by itself:

- **Code:** the node downloads the bundle, checks its version, installs any changed
  Python requirements, then switches to it and restarts. Releases sit side by side
  in `<install>/releases/<version>`; `current` and `previous` are symlinks. An
  update never starts while the node is copying a model.
- **Rollback:** the service is started by a small root-owned launcher
  (`/usr/local/sbin/ollama-o-llama-agent-launcher`) that an update can't replace. If
  a new release fails to start 3 times in a row it switches back to `previous` and
  records the bad version, which the node then refuses to retry. The cluster page
  shows it.
- **Settings, applied live with no restart:** put them in `router.yaml`:
  ```yaml
  cluster:
    agent:
      reserve_gb: 30            # free space an agent leaves after a copy
      checkin_interval_s: 30
      auto_update: true         # false freezes every node on its current version
      nodes:
        rack2: {reserve_gb: 80} # per-node override
  ```
- **Right now:** the "Update all nodes now" button (or `POST /cluster/agents/poke`)
  makes every node check in immediately.

**Limits:** the agent runs as a normal user, so it can update *itself* but not
root-level things: the systemd unit, the launcher, GPU power limits or installed
packages. To change those, re-run the join script on the node. A node started by
hand (not by the join script) shows `dev` and never self-updates.

## Temperatures and load

Agents report every GPU's temperature, utilization and power on each check-in, and
check in every 5 s once a card is within 5 °C of the warning level. The master keeps
a state per card with hysteresis (so a card hovering at a limit doesn't flap):

| state | when | node's share of work |
|---|---|---|
| ok | cool | 100 % |
| hot | ≥ `warn_c`, until ≤ `resume_c` | 50 % |
| critical | ≥ `critical_c` | 0 % (node taken out) |

A node's state is its worst card. Configure in `router.yaml` (top level, not under
`cluster:`; it also protects this machine's own cards):

```yaml
thermal:
  warn_c: 80
  critical_c: 87
  resume_c: 75
```

- **The router's own cards:** the load balancer in a group prefers the
  cooler GPU, and skips one that is critical (unless both are).
- **Remote nodes:** `GET /cluster/thermal` shows every card; group members on a hot node are used less.
- **Limit:** the master can steer load away from a hot card but cannot lower a remote
  card's power cap (that needs root on the node, and the agent runs as a normal user).

## Auto-pool: nodes join a group by themselves

A node that can run a group's model is added to that group (and so to the load balancing) with no router.yaml
edit per node. Declare it once, under `cluster:`:

```yaml
cluster:
  autopool:
    - group: worker         # an existing `groups:` entry; its declared members stay as they are
      template: worker-a     # a declared SINGLE-GPU model; every generated member copies its settings
      nodes: all             # or a list of node ids
      min_vram_gb: 15        # optional: skip smaller cards
      fetch_model: false     # true: copy the template's GGUF to a node that lacks it (via /cluster/ensure)
      interval_s: 10
      health_timeout_s: 300
```

Every `interval_s` the master looks at each **online** node that is not itself, reports a `llama-server` in its
check-in, and holds the template's GGUF (matched by its path under the node's models dir). For each GPU on such a
node it makes a member `<group>-<node>-g<gpu>`: the template with `host` (the node), `port` (template port + GPU
index), `gguf` (the node's own path) and `cuda_visible_devices` (that GPU) set. The member is loaded in the
background with `health_timeout_s`, pinned, and only **then** added to the group, so a cold load never lands on a
request. When the node goes offline (or loses the engine, the model or the GPU) its members leave the group and are
unloaded; they return by themselves with the node. While a configuration that does not contain the template is
active, the pool is off. The load balancer already prefers the least busy, coolest member, so remote GPUs share the
load like local ones.

Nothing is written to router.yaml or deleted; members exist only while the router runs. `GET /cluster/autopool`
shows each group's declared members, the pool, what is loading, the live group, and the last errors. A member that
fails to load is retried after 60 s. `fetch_model` is **off by default**: with it off, a node that lacks the file is
simply skipped (use `cluster.sync` or `POST /cluster/ensure` to put it there).

## Looking at a node

The master can read facts from a node (all need the `X-Cluster-Token` header):

| Request | Returns |
|---|---|
| `GET /cluster/nodes` | State, GPUs, disk, models (no token needed) |
| `GET /cluster/nodes/{id}/diag` | OS, driver, open ports, services, containers, build tools |
| `GET /cluster/nodes/{id}/diag/find?name=llama-server` | Where a program is |
| `POST /cluster/nodes/{id}/diag/run` `{"cmd": ["docker","ps"]}` | One read-only inspection from a fixed list; not a remote shell |
| `POST /cluster/nodes/{id}/restart` | Restarts the agent |

## Copying models

The cluster page's **copy here** button, or `POST /cluster/ensure` `{"node_id","path"}`, makes a node fetch a
model from a peer (`path` is relative to the models folder). Copies resume, are checked by size and SHA-256, never
overwrite, and keep free space in reserve. To let the master share its own model files, run an agent on the
master too.

## Uninstalling a node

```bash
sudo systemctl disable --now ollama-o-llama-agent
sudo rm -r /opt/ollama-o-llama-agent
sudo rm /etc/systemd/system/ollama-o-llama-agent.service /usr/local/sbin/ollama-o-llama-agent-launcher
```
