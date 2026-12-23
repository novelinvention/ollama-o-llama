from __future__ import annotations

import pytest

from router.models import ModelConfig, load_router_config


def test_command_line_includes_core_flags():
    cfg = ModelConfig(name="narrator", gguf="/models/x.gguf", port=18001, ctx_size=4096, n_gpu_layers=50)

    cmd = cfg.command_line("/opt/llama.cpp/llama-server")

    assert cmd == [
        "/opt/llama.cpp/llama-server",
        "-m", "/models/x.gguf",
        "-c", "4096",
        "-ngl", "50",
        "--parallel", "1",
        "--host", "127.0.0.1",
        "--port", "18001",
    ]


def test_command_line_adds_embedding_flag_only_when_set():
    cfg = ModelConfig(name="embed", gguf="/models/e.gguf", port=18002, embedding=True)

    assert "--embedding" in cfg.command_line("/bin/llama-server")

    plain = ModelConfig(name="narrator", gguf="/models/x.gguf", port=18001)
    assert "--embedding" not in plain.command_line("/bin/llama-server")


def test_command_line_omits_sampling_defaults_and_jinja_by_default():
    cfg = ModelConfig(name="narrator", gguf="/models/x.gguf", port=18001)
    cmd = cfg.command_line("/bin/llama-server")
    for flag in ("--temp", "--top-p", "--top-k", "--min-p", "--repeat-penalty", "--jinja"):
        assert flag not in cmd


def test_command_line_includes_sampling_defaults_and_jinja_when_set():
    cfg = ModelConfig(
        name="coding", gguf="/models/qwen3-coder.gguf", port=18010,
        temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, repeat_penalty=1.05, jinja=True,
    )

    cmd = cfg.command_line("/bin/llama-server")

    assert "--temp" in cmd and cmd[cmd.index("--temp") + 1] == "0.7"
    assert "--top-p" in cmd and cmd[cmd.index("--top-p") + 1] == "0.8"
    assert "--top-k" in cmd and cmd[cmd.index("--top-k") + 1] == "20"
    # 0.0 is a real min_p value, not "unset" -- must still be passed.
    assert "--min-p" in cmd and cmd[cmd.index("--min-p") + 1] == "0.0"
    assert "--repeat-penalty" in cmd and cmd[cmd.index("--repeat-penalty") + 1] == "1.05"
    assert "--jinja" in cmd


def test_load_router_config_parses_sampling_defaults_and_jinja(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  coding:
    gguf: /models/qwen3-coder.gguf
    port: 18010
    temperature: 0.7
    top_p: 0.8
    top_k: 20
    min_p: 0.0
    repeat_penalty: 1.05
    jinja: true
llama_server_bin: /bin/llama-server
""")

    cfg = load_router_config(path)

    coding = cfg.models["coding"]
    assert coding.temperature == 0.7
    assert coding.top_p == 0.8
    assert coding.top_k == 20
    assert coding.min_p == 0.0
    assert coding.repeat_penalty == 1.05
    assert coding.jinja is True


def test_preload_defaults_false():
    cfg = ModelConfig(name="narrator", gguf="/models/x.gguf", port=18001)
    assert cfg.preload is False


def test_load_router_config_defaults_parallel_to_one(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  narrator:
    gguf: /models/x.gguf
    port: 18001
llama_server_bin: /bin/llama-server
""")
    cfg = load_router_config(path)
    assert cfg.models["narrator"].parallel == 1


def test_load_router_config_parses_an_explicit_parallel_count(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  narrator:
    gguf: /models/x.gguf
    port: 18001
    parallel: 2
llama_server_bin: /bin/llama-server
""")
    cfg = load_router_config(path)
    assert cfg.models["narrator"].parallel == 2


def test_command_line_omits_tensor_split_and_split_mode_by_default():
    cfg = ModelConfig(name="narrator", gguf="/models/x.gguf", port=18001)
    cmd = cfg.command_line("/bin/llama-server")
    assert "--tensor-split" not in cmd
    assert "--split-mode" not in cmd


def test_command_line_includes_tensor_split_and_split_mode_when_set():
    cfg = ModelConfig(
        name="narrator", gguf="/models/gemma3-27b.gguf", port=18001,
        cuda_visible_devices="0,1", tensor_split="1,1", split_mode="layer",
    )

    cmd = cfg.command_line("/bin/llama-server")

    assert cmd == [
        "/bin/llama-server",
        "-m", "/models/gemma3-27b.gguf",
        "-c", "8192",
        "-ngl", "99",
        "--parallel", "1",
        "--tensor-split", "1,1",
        "--split-mode", "layer",
        "--host", "127.0.0.1",
        "--port", "18001",
    ]


def test_command_line_can_set_split_mode_without_tensor_split():
    cfg = ModelConfig(name="narrator", gguf="/models/x.gguf", port=18001, split_mode="row")
    cmd = cfg.command_line("/bin/llama-server")
    assert "--split-mode" in cmd
    assert "--tensor-split" not in cmd


def test_command_line_always_includes_parallel_defaulting_to_one():
    # --parallel is always passed and defaults to 1, so unrelated requests never share slot state.
    cfg = ModelConfig(name="narrator", gguf="/models/x.gguf", port=18001)
    cmd = cfg.command_line("/bin/llama-server")
    assert "--parallel" in cmd
    assert cmd[cmd.index("--parallel") + 1] == "1"


def test_command_line_respects_an_explicit_parallel_count():
    cfg = ModelConfig(name="narrator", gguf="/models/x.gguf", port=18001, parallel=3)
    cmd = cfg.command_line("/bin/llama-server")
    assert cmd[cmd.index("--parallel") + 1] == "3"


def test_env_sets_cuda_visible_devices_only_when_declared():
    cfg = ModelConfig(name="narrator", gguf="/models/x.gguf", port=18001, cuda_visible_devices="0,1")
    env = cfg.env({"PATH": "/usr/bin"})
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert env["PATH"] == "/usr/bin"

    no_gpu_cfg = ModelConfig(name="narrator", gguf="/models/x.gguf", port=18001)
    env2 = no_gpu_cfg.env({"PATH": "/usr/bin"})
    assert "CUDA_VISIBLE_DEVICES" not in env2


def test_env_empty_string_cuda_visible_devices_forces_no_gpu_unlike_unset():
    # Distinct from the "not declared" (None) case above: an explicit
    # empty string means "force CPU-only, no GPU visible at all" -- the
    # actual mechanism used for the CPU-embed configuration (see
    # router.yaml's embed entry) -- while None means "don't touch this
    # env var, let the process decide/inherit its own default."
    cpu_only_cfg = ModelConfig(name="embed", gguf="/models/e.gguf", port=18002, cuda_visible_devices="")
    env = cpu_only_cfg.env({"PATH": "/usr/bin"})
    assert "CUDA_VISIBLE_DEVICES" in env
    assert env["CUDA_VISIBLE_DEVICES"] == ""


def test_load_router_config_parses_example(tmp_path):
    yaml_text = """
listen:
  host: "0.0.0.0"
  port: 11435
models:
  narrator:
    gguf: "/models/narrator.gguf"
    port: 18001
    ctx_size: 8192
    n_gpu_layers: 99
    cuda_visible_devices: "0,1"
    tensor_split: "1,1"
    split_mode: "layer"
    idle_timeout_seconds: 600
    preload: true
  embed:
    gguf: "/models/embed.gguf"
    port: 18002
    embedding: true
    cuda_visible_devices: "2"
    always_on: true
llama_server_bin: "/opt/llama.cpp/llama-server"
"""
    path = tmp_path / "router.yaml"
    path.write_text(yaml_text)

    cfg = load_router_config(path)

    assert cfg.listen.port == 11435
    assert set(cfg.models) == {"narrator", "embed"}
    assert cfg.model("narrator").cuda_visible_devices == "0,1"
    assert cfg.model("narrator").preload is True
    assert cfg.model("narrator").tensor_split == "1,1"
    assert cfg.model("narrator").split_mode == "layer"
    assert cfg.model("embed").always_on is True
    assert cfg.model("embed").embedding is True
    assert cfg.model("embed").preload is False  # not declared -- defaults false
    assert cfg.model("embed").tensor_split is None
    assert cfg.model("embed").split_mode is None


def test_load_router_config_rejects_invalid_split_mode(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  narrator:
    gguf: "/models/x.gguf"
    port: 18001
    split_mode: "sideways"
llama_server_bin: "/bin/llama-server"
""")

    with pytest.raises(ValueError, match="split_mode 'sideways'"):
        load_router_config(path)


def test_load_router_config_missing_port_raises(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  narrator:
    gguf: "/models/x.gguf"
llama_server_bin: "/bin/llama-server"
""")

    with pytest.raises(ValueError, match="missing a 'port'"):
        load_router_config(path)


def test_load_router_config_missing_llama_server_bin_raises(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models: {}
""")

    with pytest.raises(ValueError, match="llama_server_bin"):
        load_router_config(path)


def test_router_config_model_lookup_error_lists_known(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  narrator:
    gguf: "/models/x.gguf"
    port: 18001
llama_server_bin: "/bin/llama-server"
""")
    cfg = load_router_config(path)

    with pytest.raises(KeyError, match="narrator"):
        cfg.model("nope")


# ----------------------------------------------------------------------
# aliases -- lets a client keep using an Ollama-style model name (e.g.
# "gemma4:e2b") that resolves to whatever router.yaml actually calls
# that role (e.g. "narrator"), so the client's own config never has to
# change to match the router's internal naming.
# ----------------------------------------------------------------------

def test_resolve_maps_alias_to_canonical_name(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  narrator:
    gguf: "/models/x.gguf"
    port: 18001
  embed:
    gguf: "/models/e.gguf"
    port: 18002
aliases:
  "gemma4:e2b": narrator
  "nomic-embed-text": embed
llama_server_bin: "/bin/llama-server"
""")
    cfg = load_router_config(path)

    assert cfg.resolve("gemma4:e2b") == "narrator"
    assert cfg.resolve("nomic-embed-text") == "embed"


def test_resolve_passes_through_a_name_that_is_not_an_alias(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  narrator:
    gguf: "/models/x.gguf"
    port: 18001
llama_server_bin: "/bin/llama-server"
""")
    cfg = load_router_config(path)

    assert cfg.resolve("narrator") == "narrator"  # already canonical
    assert cfg.resolve("nonexistent") == "nonexistent"  # unknown -- not this function's job to reject


def test_load_router_config_with_no_aliases_section_has_empty_aliases(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  narrator:
    gguf: "/models/x.gguf"
    port: 18001
llama_server_bin: "/bin/llama-server"
""")
    cfg = load_router_config(path)

    assert cfg.aliases == {}


def test_load_router_config_rejects_alias_pointing_at_unknown_model(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  narrator:
    gguf: "/models/x.gguf"
    port: 18001
aliases:
  "gemma4:e2b": nonexistent
llama_server_bin: "/bin/llama-server"
""")

    with pytest.raises(ValueError, match="unknown model 'nonexistent'"):
        load_router_config(path)


def test_load_router_config_rejects_alias_colliding_with_a_real_model_name(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  narrator:
    gguf: "/models/x.gguf"
    port: 18001
  embed:
    gguf: "/models/e.gguf"
    port: 18002
aliases:
  embed: narrator
llama_server_bin: "/bin/llama-server"
""")

    with pytest.raises(ValueError, match="same name as a declared model"):
        load_router_config(path)


# ----------------------------------------------------------------------
# groups -- a name that load-balances across several real models, e.g.
# "import" -> [import_a, import_b], one llama-server per GPU, no cross-
# GPU tensor-split at all. Which member actually serves a given request
# is decided at request time by router/load_balancer.py, not here --
# RouterConfig just holds the declared membership.
# ----------------------------------------------------------------------

def test_load_router_config_parses_groups(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  import_a:
    gguf: "/models/a.gguf"
    port: 18004
  import_b:
    gguf: "/models/b.gguf"
    port: 18005
groups:
  import: [import_a, import_b]
llama_server_bin: "/bin/llama-server"
""")
    cfg = load_router_config(path)

    assert cfg.groups == {"import": ["import_a", "import_b"]}


def test_load_router_config_with_no_groups_section_has_empty_groups(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  narrator:
    gguf: "/models/x.gguf"
    port: 18001
llama_server_bin: "/bin/llama-server"
""")
    cfg = load_router_config(path)

    assert cfg.groups == {}


def test_load_router_config_rejects_group_colliding_with_a_real_model_name(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  import:
    gguf: "/models/x.gguf"
    port: 18001
  import_a:
    gguf: "/models/a.gguf"
    port: 18004
groups:
  import: [import_a]
llama_server_bin: "/bin/llama-server"
""")

    with pytest.raises(ValueError, match="same name as a declared model"):
        load_router_config(path)


def test_load_router_config_rejects_group_colliding_with_an_alias(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  narrator:
    gguf: "/models/x.gguf"
    port: 18001
  import_a:
    gguf: "/models/a.gguf"
    port: 18004
aliases:
  import: narrator
groups:
  import: [import_a]
llama_server_bin: "/bin/llama-server"
""")

    with pytest.raises(ValueError, match="same name as a declared alias"):
        load_router_config(path)


def test_load_router_config_rejects_group_with_unknown_member(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  import_a:
    gguf: "/models/a.gguf"
    port: 18004
groups:
  import: [import_a, nonexistent]
llama_server_bin: "/bin/llama-server"
""")

    with pytest.raises(ValueError, match="unknown model 'nonexistent'"):
        load_router_config(path)


def test_load_router_config_rejects_empty_group(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  import_a:
    gguf: "/models/a.gguf"
    port: 18004
groups:
  import: []
llama_server_bin: "/bin/llama-server"
""")

    with pytest.raises(ValueError, match="no members"):
        load_router_config(path)


def test_command_line_omits_moe_offload_and_perf_flags_by_default():
    cmd = ModelConfig(name="narrator", gguf="/models/x.gguf", port=18001).command_line("/bin/llama-server")
    for flag in ("--n-cpu-moe", "--flash-attn", "-ctk", "-ctv", "-b", "-ub", "-t"):
        assert flag not in cmd


def test_command_line_includes_moe_offload_and_perf_flags_when_set():
    cfg = ModelConfig(
        name="moe", gguf="/models/moe.gguf", port=18015, n_cpu_moe=14, flash_attn="on",
        cache_type_k="q8_0", cache_type_v="q8_0", batch_size=2048, ubatch_size=512, threads=4,
    )

    cmd = cfg.command_line("/bin/llama-server")

    for flag, value in (("--n-cpu-moe", "14"), ("--flash-attn", "on"), ("-ctk", "q8_0"), ("-ctv", "q8_0"),
                        ("-b", "2048"), ("-ub", "512"), ("-t", "4")):
        assert cmd[cmd.index(flag) + 1] == value


def test_n_cpu_moe_zero_is_still_passed():
    # 0 is a real value ("no layers' experts on CPU"), not "unset".
    cmd = ModelConfig(name="m", gguf="/m.gguf", port=1, n_cpu_moe=0).command_line("/bin/llama-server")
    assert cmd[cmd.index("--n-cpu-moe") + 1] == "0"


def test_load_router_config_parses_moe_offload_and_perf_fields(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  moe:
    gguf: /models/moe.gguf
    port: 18015
    n_cpu_moe: 14
    flash_attn: "on"
    cache_type_k: q8_0
    cache_type_v: q8_0
    batch_size: 2048
    ubatch_size: 512
    threads: 4
llama_server_bin: /bin/llama-server
""")

    moe = load_router_config(path).models["moe"]

    assert (moe.n_cpu_moe, moe.flash_attn, moe.cache_type_k, moe.cache_type_v) == (14, "on", "q8_0", "q8_0")
    assert (moe.batch_size, moe.ubatch_size, moe.threads) == (2048, 512, 4)


def test_unquoted_yaml_on_for_flash_attn_is_coerced(tmp_path):
    # YAML 1.1 parses an unquoted `on` as the boolean True.
    path = tmp_path / "router.yaml"
    path.write_text("models:\n  m:\n    gguf: /m.gguf\n    port: 1\n    flash_attn: on\nllama_server_bin: /bin/llama-server\n")

    assert load_router_config(path).models["m"].flash_attn == "on"


@pytest.mark.parametrize("field,value", [("flash_attn", "maybe"), ("cache_type_k", "q9_9"), ("cache_type_v", "int8")])
def test_load_router_config_rejects_invalid_perf_values(tmp_path, field, value):
    path = tmp_path / "router.yaml"
    path.write_text(f"models:\n  m:\n    gguf: /m.gguf\n    port: 1\n    {field}: {value}\nllama_server_bin: /bin/llama-server\n")

    with pytest.raises(ValueError, match=field):
        load_router_config(path)


def test_extra_args_are_appended_verbatim_and_last():
    cfg = ModelConfig(
        name="glm", gguf="/m.gguf", port=1, threads=2,
        extra_args=("--chat-template-kwargs", '{"enable_thinking": false}'),
    )

    cmd = cfg.command_line("/bin/llama-server")

    assert cmd[-2:] == ["--chat-template-kwargs", '{"enable_thinking": false}']
    assert cmd.index("-t") < cmd.index("--chat-template-kwargs")


def test_extra_args_default_to_nothing():
    assert ModelConfig(name="m", gguf="/m.gguf", port=1).extra_args == ()


def test_load_router_config_parses_extra_args(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text("""
models:
  glm:
    gguf: /m.gguf
    port: 1
    extra_args: ["--chat-template-kwargs", '{"enable_thinking": false}']
llama_server_bin: /bin/llama-server
""")

    assert load_router_config(path).models["glm"].extra_args == ("--chat-template-kwargs", '{"enable_thinking": false}')


def test_model_host_is_read_from_yaml_so_a_model_can_live_on_a_cluster_node(tmp_path):
    f = tmp_path / "r.yaml"
    f.write_text("llama_server_bin: x\nmodels:\n  local: {gguf: a.gguf, port: 1}\n  remote: {gguf: b.gguf, port: 2, host: 192.0.2.9}\n")
    cfg = load_router_config(f)
    assert cfg.models["local"].base_url == "http://127.0.0.1:1"
    assert cfg.models["remote"].base_url == "http://192.0.2.9:2" and "192.0.2.9" in cfg.models["remote"].command_line("x")


def _split_cfg(tmp_path, body):
    f = tmp_path / "r.yaml"
    f.write_text("llama_server_bin: x\nmodels:\n" + body)
    return load_router_config(f)


def test_a_model_spanning_several_gpus_defaults_to_tensor_split(tmp_path):
    cfg = _split_cfg(tmp_path, '  big: {gguf: a.gguf, port: 1, cuda_visible_devices: "0,1"}\n')
    assert cfg.models["big"].split_mode == "tensor"
    assert "--split-mode" in cfg.models["big"].command_line("x") and cfg.models["big"].command_line("x")[cfg.models["big"].command_line("x").index("--split-mode") + 1] == "tensor"


def test_single_gpu_and_unpinned_models_get_no_split_mode(tmp_path):
    cfg = _split_cfg(tmp_path, '  one: {gguf: a.gguf, port: 1, cuda_visible_devices: "0"}\n  none: {gguf: b.gguf, port: 2}\n')
    assert cfg.models["one"].split_mode is None and cfg.models["none"].split_mode is None


def test_an_explicit_split_mode_overrides_the_tensor_default(tmp_path):
    cfg = _split_cfg(tmp_path,
                     '  a: {gguf: a.gguf, port: 1, cuda_visible_devices: "0,1", split_mode: layer}\n'
                     '  b: {gguf: b.gguf, port: 2, cuda_visible_devices: "0,1", extra_args: ["-sm", "layer"]}\n')
    assert cfg.models["a"].split_mode == "layer"
    assert cfg.models["b"].split_mode is None and "--split-mode" not in cfg.models["b"].command_line("x")   # -sm comes from extra_args


def test_server_bin_replaces_the_routers_llama_server_for_that_model_only():
    from router.models import ModelConfig
    plain = ModelConfig(name="a", gguf="/a.gguf", port=1)
    bound = ModelConfig(name="b", gguf="/b.gguf", port=2, server_bin="/opt/ink2/launch.sh")
    assert plain.command_line("/usr/bin/llama-server")[0] == "/usr/bin/llama-server"
    assert bound.command_line("/usr/bin/llama-server")[0] == "/opt/ink2/launch.sh"
    assert bound.command_line("/usr/bin/llama-server")[1:5] == ["-m", "/b.gguf", "-c", "8192"]
