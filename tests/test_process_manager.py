from __future__ import annotations

import pytest

from router.process_manager import ProcessManager, ProcessManagerError
from tests.conftest import FakeClock, FakeHealthChecker, FakeSpawner, make_router_config


def make_manager(router_config, spawner, health_checker, clock, **kwargs) -> ProcessManager:
    return ProcessManager(
        config=router_config,
        spawner=spawner,
        health_checker=health_checker,
        clock=clock,
        health_poll_interval=0,  # no real waiting in tests
        **kwargs,
    )


async def test_ensure_loaded_spawns_and_returns_healthy_handle(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)

    handle = await pm.ensure_loaded("narrator")

    assert handle.model_name == "narrator"
    assert handle.base_url == "http://127.0.0.1:18001"
    assert handle.is_alive()
    assert len(spawner.calls) == 1
    cmd, env = spawner.calls[0]
    assert cmd[0] == "/fake/llama-server"
    assert "-m" in cmd and "/fake/narrator.gguf" in cmd
    assert "--port" in cmd and "18001" in cmd


async def test_ensure_loaded_reuses_running_process(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)

    first = await pm.ensure_loaded("narrator")
    second = await pm.ensure_loaded("narrator")

    assert first is second
    assert len(spawner.calls) == 1  # only spawned once


async def test_ensure_loaded_updates_last_used_on_reuse(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)

    await pm.ensure_loaded("narrator")
    clock.advance(50)
    handle = await pm.ensure_loaded("narrator")

    assert handle.last_used == 50


async def test_ensure_loaded_respawns_after_process_dies(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)

    first = await pm.ensure_loaded("narrator")
    first.process.die()

    second = await pm.ensure_loaded("narrator")

    assert second is not first
    assert second.is_alive()
    assert len(spawner.calls) == 2


async def test_ensure_loaded_waits_for_health_before_returning(router_config, spawner, clock):
    health_checker = FakeHealthChecker()
    health_checker.unhealthy_until_call["http://127.0.0.1:18001"] = 3  # first 3 polls fail
    pm = make_manager(router_config, spawner, health_checker, clock)

    handle = await pm.ensure_loaded("narrator")

    assert handle.is_alive()
    assert health_checker.calls == 4  # 3 failures + the one that succeeds


async def test_ensure_loaded_raises_and_kills_process_if_never_healthy(router_config, spawner):
    # Deliberately uses the real (wall-clock) clock, not the FakeClock
    # fixture: this test needs the health_timeout deadline to actually
    # elapse, which a manually-advanced fake clock never does on its own
    # (a first attempt at this test with FakeClock hung forever spinning
    # `while clock() < deadline` against a clock nothing was advancing).
    health_checker = FakeHealthChecker()
    health_checker.always_unhealthy.add("http://127.0.0.1:18001")
    pm = ProcessManager(
        config=router_config,
        spawner=spawner,
        health_checker=health_checker,
        health_timeout=0.05,
        health_poll_interval=0.01,
    )

    with pytest.raises(ProcessManagerError, match="did not become healthy"):
        await pm.ensure_loaded("narrator")

    assert pm.get_loaded("narrator") is None


async def test_ensure_loaded_marks_handle_healthy_only_after_health_check_passes(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)

    handle = await pm.ensure_loaded("narrator")

    assert handle.healthy is True
    assert pm.describe_loaded()[0]["healthy"] is True


async def test_ensure_loaded_health_timeout_override_takes_precedence(router_config, spawner):
    # Deliberately real (wall-clock) health_poll_interval/timeout, same
    # reasoning as test_ensure_loaded_raises_and_kills_process_if_never_
    # healthy above -- the deadline must actually elapse.
    health_checker = FakeHealthChecker()
    health_checker.always_unhealthy.add("http://127.0.0.1:18001")
    pm = ProcessManager(
        config=router_config, spawner=spawner, health_checker=health_checker,
        health_timeout=60.0, health_poll_interval=0.01,  # would hang the test if NOT overridden
    )

    with pytest.raises(ProcessManagerError, match="did not become healthy within 0.05s"):
        await pm.ensure_loaded("narrator", health_timeout=0.05)


async def test_ensure_loaded_unknown_model_raises_with_known_models_listed(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)

    with pytest.raises(KeyError, match="embed, narrator"):
        await pm.ensure_loaded("nonexistent")


async def test_loaded_models_reflects_live_processes_only(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)

    await pm.ensure_loaded("narrator")
    assert pm.loaded_models() == ["narrator"]

    handle = pm.get_loaded("narrator")
    handle.process.die()
    assert pm.loaded_models() == []
    assert pm.get_loaded("narrator") is None


async def test_evict_idle_kills_model_past_its_timeout(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)
    handle = await pm.ensure_loaded("narrator")  # idle_timeout_seconds=600 by default

    clock.advance(599)
    assert await pm.evict_idle() == []
    assert handle.is_alive()

    clock.advance(2)
    evicted = await pm.evict_idle()

    assert evicted == ["narrator"]
    assert not handle.is_alive()
    assert handle.process.terminated
    assert pm.get_loaded("narrator") is None


async def test_evict_idle_never_evicts_always_on_model(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)
    handle = await pm.ensure_loaded("embed")

    clock.advance(10_000)
    evicted = await pm.evict_idle()

    assert evicted == []
    assert handle.is_alive()


async def test_evict_idle_resets_after_reuse(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)
    await pm.ensure_loaded("narrator")

    clock.advance(500)
    await pm.ensure_loaded("narrator")  # touches last_used
    clock.advance(500)  # 500 < 600 since last touch

    assert await pm.evict_idle() == []


async def test_shutdown_kills_every_running_process(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)
    narrator = await pm.ensure_loaded("narrator")
    embed = await pm.ensure_loaded("embed")

    await pm.shutdown()

    assert not narrator.is_alive()
    assert not embed.is_alive()
    assert pm.loaded_models() == []


async def test_shutdown_never_touches_processes_it_did_not_spawn(router_config, spawner, health_checker, clock):
    # Regression guard for the standing constraint in the original plan: this
    # manager must only ever kill processes it spawned itself (never,
    # say, a host's already-running Ollama). Shutdown with nothing loaded
    # should be a no-op, not an attempt to find/kill anything else.
    pm = make_manager(router_config, spawner, health_checker, clock)

    await pm.shutdown()  # nothing loaded -- must not raise or spawn anything

    assert spawner.calls == []


async def test_concurrent_ensure_loaded_only_spawns_once(router_config, spawner, health_checker, clock):
    import asyncio

    pm = make_manager(router_config, spawner, health_checker, clock)

    handles = await asyncio.gather(*(pm.ensure_loaded("narrator") for _ in range(5)))

    assert len(spawner.calls) == 1
    assert all(h is handles[0] for h in handles)


async def test_spawn_failure_propagates_and_does_not_register_handle(router_config, health_checker, clock):
    spawner = FakeSpawner(fail_for={"/fake/narrator.gguf"})
    pm = make_manager(router_config, spawner, health_checker, clock)

    with pytest.raises(OSError, match="fake spawn failure"):
        await pm.ensure_loaded("narrator")

    assert pm.get_loaded("narrator") is None


# ------------------------------------------------------------------
# Pinning: runtime override of "should this model stay loaded"
# ------------------------------------------------------------------

def test_pinned_set_seeded_from_always_on_and_preload_at_construction(router_config, spawner, health_checker, clock):
    # router_config (tests/conftest.make_router_config) declares "embed"
    # as always_on=True and "narrator" plain -- pin state should reflect
    # that immediately, before anything is even loaded.
    pm = make_manager(router_config, spawner, health_checker, clock)

    assert pm.is_pinned("embed") is True
    assert pm.is_pinned("narrator") is False
    assert pm.pinned_models() == ["embed"]


def test_pin_protects_a_previously_unpinned_model(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)

    pm.pin("narrator")

    assert pm.is_pinned("narrator") is True
    assert pm.pinned_models() == ["embed", "narrator"]


def test_pin_unknown_model_raises_with_known_models_listed(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)

    with pytest.raises(KeyError, match="embed, narrator"):
        pm.pin("nonexistent")


def test_unpin_is_idempotent_and_never_raises(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)

    pm.unpin("embed")
    assert pm.is_pinned("embed") is False
    pm.unpin("embed")  # unpinning again is a no-op, not an error
    pm.unpin("nonexistent-model")  # unknown name is also a no-op, not an error


async def test_unpin_takes_effect_on_the_next_evict_idle_pass(router_config, spawner, health_checker, clock):
    # embed is always_on=True in config -- pinned by default -- but a
    # live unpin() must actually stop protecting it, not just be ignored
    # in favor of the static config flag.
    pm = make_manager(router_config, spawner, health_checker, clock)
    handle = await pm.ensure_loaded("embed")
    pm.unpin("embed")

    clock.advance(10_000)  # embed has no idle_timeout_seconds override -- default 600
    evicted = await pm.evict_idle()

    assert evicted == ["embed"]
    assert not handle.is_alive()


async def test_pin_protects_an_already_loaded_model_from_eviction(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)
    handle = await pm.ensure_loaded("narrator")  # not pinned by default
    pm.pin("narrator")

    clock.advance(10_000)
    evicted = await pm.evict_idle()

    assert evicted == []
    assert handle.is_alive()


async def test_preload_pinned_loads_every_preload_true_model(spawner, health_checker, clock):
    from router.models import ListenConfig, ModelConfig, RouterConfig

    config = RouterConfig(
        listen=ListenConfig(port=11435),
        models={
            "narrator": ModelConfig(name="narrator", gguf="/fake/narrator.gguf", port=18001, preload=True),
            "import": ModelConfig(name="import", gguf="/fake/import.gguf", port=18003),  # not preloaded
            "embed": ModelConfig(name="embed", gguf="/fake/embed.gguf", port=18002, embedding=True, preload=True),
        },
        llama_server_bin="/fake/llama-server",
    )
    pm = make_manager(config, spawner, health_checker, clock)

    preloaded = await pm.preload_pinned()

    assert sorted(preloaded) == ["embed", "narrator"]
    assert sorted(pm.loaded_models()) == ["embed", "narrator"]
    assert pm.get_loaded("import") is None
    # preload=True also seeds the pinned set (ProcessManager.__init__),
    # so both are already protected from idle eviction with no extra call.
    assert pm.is_pinned("narrator") is True
    assert pm.is_pinned("embed") is True
    assert pm.is_pinned("import") is False


async def test_preload_pinned_with_nothing_configured_is_a_noop(router_config, spawner, health_checker, clock):
    # router_config's models have no preload=True set -- preload_pinned()
    # should load nothing and spawn nothing.
    pm = make_manager(router_config, spawner, health_checker, clock)

    preloaded = await pm.preload_pinned()

    assert preloaded == []
    assert pm.loaded_models() == []
    assert spawner.calls == []


async def test_unload_kills_a_loaded_model_regardless_of_pin_state(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)
    handle = await pm.ensure_loaded("embed")  # pinned (always_on) by default
    assert pm.is_pinned("embed") is True

    was_loaded = await pm.unload("embed")

    assert was_loaded is True
    assert not handle.is_alive()
    assert pm.get_loaded("embed") is None
    # unload() doesn't change pin state -- it's still pinned, just not
    # currently running.
    assert pm.is_pinned("embed") is True


async def test_unload_of_a_model_that_is_not_loaded_returns_false(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)

    was_loaded = await pm.unload("narrator")

    assert was_loaded is False


async def test_describe_loaded_pinned_field_reflects_runtime_override(router_config, spawner, health_checker, clock):
    pm = make_manager(router_config, spawner, health_checker, clock)
    await pm.ensure_loaded("narrator")
    await pm.ensure_loaded("embed")
    pm.unpin("embed")  # override the always_on default live

    described = {d["model"]: d for d in pm.describe_loaded()}

    assert described["narrator"]["pinned"] is False
    assert described["narrator"]["always_on"] is False
    assert described["embed"]["pinned"] is False  # live override took effect
    assert described["embed"]["always_on"] is True  # config default unchanged
