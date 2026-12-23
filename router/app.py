"""FastAPI app: the Ollama-shaped HTTP surface, wiring incoming requests
through router.translate's pure reshaping functions to process_manager
(model lifecycle) and backend (the actual llama.cpp calls) -- and, since
Phase 3, recording every request through telemetry (router/telemetry.py)
and exposing it plus GPU/model status under /router/* for the debugging
dashboard (Phase 4), which this module also serves as static files.

Only implements the Ollama routes the client's Ollama library (and the
ChromaDB Ollama embedding function it configures) actually call -- see
the original plan Phase 2's endpoint table. create_app() takes its dependencies as
constructor arguments (no global state) so tests can wire in fakes for
the process manager's spawner/health-checker, the chat backend, and (as
of Phase 3) GPU status -- exercising the whole HTTP surface with no
llama.cpp installed, no real GPU, and no real subprocess spawned.
"""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from router import translate
from router.backend import BackendError, ChatBackend
from router.cluster.autopool import AutoPool
from router.cluster.service import ClusterService
from router.cluster.thermal import ThermalTracker
from router.gpu_status import GpuStatusProvider, NvidiaSmiGpuStatusProvider
from router.load_balancer import pick_member
from router.models import RouterConfig
from router.process_manager import ProcessManager, ProcessManagerError
from router.telemetry import Telemetry

logger = logging.getLogger(__name__)

_DEFAULT_DASHBOARD_DIR = Path(__file__).resolve().parent.parent / "dashboard"


class OllamaHTTPError(Exception):
    """Raised to produce an Ollama-shaped `{"error": ...}` JSON body
    instead of FastAPI's default `{"detail": ...}` -- kept distinct from
    HTTPException so the response shape actually matches what an Ollama
    client might expect, on the (currently rare) chance a caller inspects
    error bodies rather than just status codes. Also used, loosely, for
    the router's own /router/* 404s -- same `{"error": ...}` shape is a
    reasonable default even outside the Ollama-compatibility surface."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        self.message = message


def create_app(
    process_manager: ProcessManager,
    backend: ChatBackend,
    router_config: RouterConfig,
    telemetry: Telemetry | None = None,
    gpu_status: GpuStatusProvider | None = None,
    dashboard_dir: Path | None = _DEFAULT_DASHBOARD_DIR,
    cluster: "ClusterService | None" = None,
    thermal: "ThermalTracker | None" = None,
    autopool: "AutoPool | None" = None,
) -> FastAPI:
    telemetry = telemetry or Telemetry()
    gpu_status = gpu_status or NvidiaSmiGpuStatusProvider()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if router_config.configurations and router_config.active_configuration:
            # Configuration-switching is in use -- bring up
            # active_configuration's whole model set the same way a live
            # POST /router/configurations/{name}/activate would, instead
            # of the plain preload_pinned() path below (which knows
            # nothing about configurations and would preload EVERY
            # preload:true model regardless of which configuration is
            # meant to be active right now -- e.g. it would eagerly load
            # a "coding" model even while "default" is what's wanted).
            result = await process_manager.activate_configuration(router_config.active_configuration)
            logger.info(
                "activated configuration %r at startup: %s",
                router_config.active_configuration, ", ".join(result["models"]),
            )
        else:
            # Eager-load whatever router.yaml marks preload: true -- e.g.
            # a model kept on slow storage where the point is to pay the
            # load cost exactly once, at boot, never on a player's first
            # turn. preload_pinned() also seeded these into
            # ProcessManager's runtime pinned set at construction (see
            # ProcessManager.__init__), so they're already protected from
            # the eviction loop about to start below -- a caller can
            # still override that live via /router/models/{name}/unpin.
            preloaded = await process_manager.preload_pinned()
            if preloaded:
                logger.info("preloaded at startup: %s", ", ".join(preloaded))
        process_manager.start_eviction_loop()
        if cluster:
            cluster.start()
        if autopool:
            autopool.start()
        try:
            yield
        finally:
            if autopool:
                await autopool.stop()
            if cluster:
                await cluster.stop()
            await process_manager.shutdown()

    app = FastAPI(title="ollama-o-llama router", lifespan=lifespan)
    # Exposed mainly so tests (and any future admin tooling) can reach
    # the same instances create_app wired up, including the defaults
    # constructed above when the caller didn't pass its own.
    app.state.telemetry = telemetry
    app.state.gpu_status = gpu_status
    app.state.thermal = thermal
    if cluster:
        cluster.install(app)
    if autopool:
        autopool.install(app)
    from router import config_admin
    config_admin.install(app, router_config, gpu_status, process_manager)
    require_control = config_admin.control_guard(router_config)

    @app.exception_handler(OllamaHTTPError)
    async def _handle_ollama_error(request: Request, exc: OllamaHTTPError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.message})

    async def _resolve(model_name: str):
        """ensure_loaded() + turn its failure modes into Ollama-shaped
        HTTP errors instead of raw 500s/tracebacks."""
        try:
            return await process_manager.ensure_loaded(model_name)
        except KeyError:
            raise OllamaHTTPError(404, f"model '{model_name}' not found, try pulling it first")
        except ProcessManagerError as exc:
            raise OllamaHTTPError(500, str(exc))

    async def _dispatch_target(model_name: str) -> str:
        """The full name-to-real-model pipeline for an incoming request:
        alias -> canonical name, then (if that canonical name is a
        load-balancer group) -> whichever real member should handle THIS
        request right now. Every request handler below calls this once,
        immediately after reading `model` from the body -- the result is
        what ProcessManager/telemetry/backend all key off; `model` itself
        (the caller's original string) is what still gets echoed back in
        responses, exactly like plain alias resolution already does.
        `await`s now (pick_member queries live GPU utilization for its
        stuck-member check) -- was a plain sync function before that."""
        canonical = router_config.resolve(model_name)
        members = router_config.groups.get(canonical)
        if members is not None:
            return await pick_member(members, telemetry, process_manager, router_config, gpu_status, thermal, cluster)
        return canonical

    # ------------------------------------------------------------------
    # Ollama-compatible routes
    # ------------------------------------------------------------------

    @app.get("/api/tags")
    async def get_tags() -> dict:
        # Includes alias AND group names alongside real model names -- a
        # client checking "is <name> available" (e.g. the client application's admin UI)
        # needs to find whatever name it actually asks for, not just the
        # canonical ones router.yaml happens to use internally.
        all_names = sorted(set(router_config.models) | set(router_config.aliases) | set(router_config.groups))
        return translate.tags_response(all_names)

    def _running_names() -> list[str]:
        """Names a client can use right now: models loaded on the cards, plus any alias or group that
        resolves to (or has a member in) a loaded model."""
        loaded = set(process_manager.loaded_models())
        names = set(loaded)
        names |= {a for a in router_config.aliases if router_config.resolve(a) in loaded}
        for g, members in router_config.groups.items():
            if any(router_config.resolve(m) in loaded for m in members):
                names.add(g)
        return sorted(names)

    # OpenAI-compatible model list. Only what is running on the cards right now (loaded models and the aliases /
    # groups that point at them): the point is to tell a harness what it can use, not everything declared.
    @app.get("/v1/models")
    async def v1_models() -> dict:
        return translate.openai_models_response(_running_names())

    @app.get("/v1/models/{model_id:path}")
    async def v1_model(model_id: str):
        if model_id not in _running_names():
            return _openai_error(404, f"The model '{model_id}' is not running", "invalid_request_error")
        return translate.openai_model_object(model_id)

    # Ollama's model details: coding harnesses call this to learn a model's context limit (model_info.*.context_length).
    # An alias reports its target; a group reports its smallest member (what a request can count on whichever answers).
    @app.post("/api/show")
    async def show(request: Request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        name = (body.get("model") or body.get("name") or "") if isinstance(body, dict) else ""
        canonical = router_config.resolve(name)
        members = router_config.groups.get(canonical)
        names = list(members) if members else [canonical]
        configs = [router_config.models[n] for n in (router_config.resolve(m) for m in names) if n in router_config.models]
        if not name or not configs:
            return JSONResponse(status_code=404, content={"error": f"model '{name}' not found"})
        return translate.show_response(name, min(c.ctx_size for c in configs),
                                       embedding=all(getattr(c, "embedding", False) for c in configs))

    @app.post("/api/chat")
    async def chat(request: Request):
        body = await request.json()
        # `model` is echoed back to the caller exactly as requested (so a
        # client that asked for an alias, e.g. "gemma4:e2b", sees that
        # same name in the response); `canonical` is what actually
        # drives process lookup/telemetry -- ProcessManager keys its
        # state by name, so an unresolved alias and its target would
        # look like two different models and spawn two processes
        # fighting over one port (see RouterConfig.resolve's docstring).
        model = body["model"]
        canonical = await _dispatch_target(model)
        stream = body.get("stream", True)
        req_id = telemetry.start_request("chat_stream" if stream else "chat", canonical, body.get("messages"))

        try:
            handle = await _resolve(canonical)
        except OllamaHTTPError as exc:
            telemetry.finish_request(req_id, status="error", error=exc.message)
            raise

        openai_payload = translate.ollama_chat_request_to_openai(body)

        if stream:
            async def event_stream():
                try:
                    async for raw_line in backend.stream_chat_completions(handle.base_url, openai_payload):
                        parsed = translate.parse_openai_sse_line(raw_line)
                        if parsed is translate.SSE_SKIP:
                            continue
                        ollama_line = translate.openai_sse_data_to_ollama_ndjson(parsed, model)
                        telemetry.record_chunk(req_id, ollama_line["message"]["content"])
                        yield json.dumps(ollama_line) + "\n"
                        if ollama_line["done"]:
                            telemetry.finish_request(req_id, status="done")
                            break
                except asyncio.CancelledError:
                    # The client disconnected mid-stream (e.g. closed the
                    # connection early) -- Starlette cancels this
                    # generator, and CancelledError is NOT an Exception
                    # subclass, so the `except Exception` below would
                    # never see it, leaving the telemetry record stuck at
                    # status="running" forever. Caught a real instance of
                    # exactly this during manual end-to-end testing
                    # (`curl | head` truncating a stream) -- llama-server
                    # correctly stopped generating, but the router's own
                    # telemetry never found out. Must still re-raise so
                    # the cancellation actually propagates.
                    telemetry.finish_request(req_id, status="error", error="client disconnected before the stream finished")
                    raise
                except Exception as exc:
                    telemetry.finish_request(req_id, status="error", error=str(exc))
                    raise

            return StreamingResponse(event_stream(), media_type="application/x-ndjson")

        try:
            resp = await backend.chat_completions(handle.base_url, openai_payload)
        except BackendError as exc:
            # Convert to the router's own OllamaHTTPError (a real,
            # registered exception handler -- see its own docstring)
            # instead of letting this bubble up unconverted: FastAPI's
            # default handler turns any un-handled exception into an
            # opaque 500 with no body detail, discarding the real reason
            # BackendError went to the trouble of preserving (e.g. a
            # context-overflow 400) regardless of what actually happened.
            telemetry.finish_request(req_id, status="error", error=str(exc))
            raise OllamaHTTPError(exc.status_code, str(exc)) from exc
        except Exception as exc:
            telemetry.finish_request(req_id, status="error", error=str(exc))
            raise
        ollama_resp = translate.openai_chat_response_to_ollama(resp, model)
        telemetry.record_chunk(req_id, ollama_resp["message"]["content"])
        telemetry.finish_request(req_id, status="done")
        return ollama_resp

    @app.post("/api/generate")
    async def generate(request: Request) -> dict:
        """An EMPTY prompt is the Ollama library's preload trick: ensure_loaded() below already blocks until the
        model is healthy, so there is nothing to do but report done. A non-empty prompt is sent to the backend as a
        single-user-message chat completion and reshaped back into Ollama's /api/generate response.
        """
        body = await request.json()
        model = body["model"]
        prompt = body.get("prompt", "")
        canonical = await _dispatch_target(model)
        req_id = telemetry.start_request("generate", canonical, prompt)
        try:
            handle = await _resolve(canonical)
        except OllamaHTTPError as exc:
            telemetry.finish_request(req_id, status="error", error=exc.message)
            raise

        if not prompt:
            telemetry.finish_request(req_id, status="done")
            return translate.generate_preload_response(model)

        openai_payload = translate.ollama_generate_request_to_openai(body)
        try:
            resp = await backend.chat_completions(handle.base_url, openai_payload)
        except BackendError as exc:
            # Same conversion as the /api/chat non-streaming branch above, so the backend's real error and status
            # code reach the caller.
            telemetry.finish_request(req_id, status="error", error=str(exc))
            raise OllamaHTTPError(exc.status_code, str(exc)) from exc
        except Exception as exc:
            telemetry.finish_request(req_id, status="error", error=str(exc))
            raise
        ollama_resp = translate.openai_chat_response_to_ollama_generate(resp, model)
        telemetry.record_chunk(req_id, ollama_resp["response"])
        telemetry.finish_request(req_id, status="done")
        return ollama_resp

    @app.post("/api/embeddings")
    async def embeddings(request: Request) -> dict:
        body = await request.json()
        model = body["model"]
        canonical = await _dispatch_target(model)
        req_id = telemetry.start_request("embeddings", canonical, body.get("prompt"))
        try:
            handle = await _resolve(canonical)
        except OllamaHTTPError as exc:
            telemetry.finish_request(req_id, status="error", error=exc.message)
            raise
        openai_payload = translate.ollama_embeddings_request_to_openai(body)
        try:
            resp = await backend.embeddings(handle.base_url, openai_payload)
        except BackendError as exc:
            # Same conversion as /api/chat and /api/generate above.
            telemetry.finish_request(req_id, status="error", error=str(exc))
            raise OllamaHTTPError(exc.status_code, str(exc)) from exc
        except Exception as exc:
            telemetry.finish_request(req_id, status="error", error=str(exc))
            raise
        telemetry.finish_request(req_id, status="done")
        return translate.openai_embeddings_response_to_ollama(resp)

    @app.post("/api/pull")
    async def pull(request: Request):
        body = await request.json()
        model = body.get("model", "")
        req_id = telemetry.start_request("pull", model, None)
        response = translate.pull_unsupported_response(model)
        telemetry.finish_request(req_id, status="error", error=response["error"])

        async def event_stream():
            yield json.dumps(response) + "\n"

        return StreamingResponse(event_stream(), media_type="application/x-ndjson")

    # ------------------------------------------------------------------
    # OpenAI-compatible surface -- /v1/chat/completions only, for a client
    # that only knows how to talk that shape (e.g. OpenCode, or any other
    # agentic-coding CLI wired for "OpenAI-compatible" rather than
    # Ollama-native) rather than the /api/* routes above. Real Ollama
    # exposes both /api/chat AND its own /v1/chat/completions shim; this
    # router only had the former until now. A near-total passthrough,
    # not a translation layer like /api/chat above: backend.py already
    # builds an OpenAI-shaped payload to talk to llama-server for EVERY
    # request (llama-server's own native surface IS OpenAI's), so a
    # client that already sends OpenAI shape needs nothing reshaped on
    # the way in, and llama-server's response needs nothing reshaped on
    # the way out either -- only alias/group resolution and telemetry are
    # genuinely this router's job here.
    # ------------------------------------------------------------------

    def _openai_error(status_code: int, message: str, error_type: str = "invalid_request_error") -> JSONResponse:
        """OpenAI's own error shape ({"error": {"message", "type", "code"}})
        -- distinct from OllamaHTTPError's flat {"error": "string"}, which
        a real OpenAI-compatible client (this route's whole reason to
        exist) has no reason to expect and may fail to parse."""
        return JSONResponse(status_code=status_code, content={
            "error": {"message": message, "type": error_type, "code": status_code},
        })

    @app.post("/v1/chat/completions")
    async def v1_chat_completions(request: Request):
        body = await request.json()
        model = body.get("model", "")
        canonical = await _dispatch_target(model)
        stream = bool(body.get("stream", False))  # OpenAI's own default is False, unlike Ollama's True
        req_id = telemetry.start_request("chat_stream" if stream else "chat", canonical, body.get("messages"))

        try:
            handle = await process_manager.ensure_loaded(canonical)
        except KeyError:
            telemetry.finish_request(req_id, status="error", error=f"model '{model}' not found")
            return _openai_error(404, f"model '{model}' not found, try pulling it first", "not_found_error")
        except ProcessManagerError as exc:
            telemetry.finish_request(req_id, status="error", error=str(exc))
            return _openai_error(500, str(exc), "server_error")

        if stream:
            async def event_stream():
                try:
                    async for raw_line in backend.stream_chat_completions(handle.base_url, body):
                        line = raw_line.strip()
                        if not line:
                            continue  # SSE framing blank lines -- regenerated below, not forwarded verbatim
                        parsed = translate.parse_openai_sse_line(line)
                        if parsed is not translate.SSE_SKIP and parsed is not None:
                            choices = parsed.get("choices") or [{}]
                            telemetry.record_chunk(req_id, (choices[0].get("delta") or {}).get("content") or "")
                        # Forward the REAL line verbatim -- this route's whole
                        # point is zero reshaping of what llama-server said.
                        yield line + "\n\n"
                        if parsed is None:  # the `[DONE]` sentinel
                            telemetry.finish_request(req_id, status="done")
                            break
                except asyncio.CancelledError:
                    telemetry.finish_request(req_id, status="error", error="client disconnected before the stream finished")
                    raise
                except BackendError as exc:
                    telemetry.finish_request(req_id, status="error", error=str(exc))
                    yield f"data: {json.dumps({'error': {'message': str(exc), 'type': 'server_error', 'code': exc.status_code}})}\n\n"
                except Exception as exc:
                    telemetry.finish_request(req_id, status="error", error=str(exc))
                    raise

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        try:
            resp = await backend.chat_completions(handle.base_url, body)
        except BackendError as exc:
            telemetry.finish_request(req_id, status="error", error=str(exc))
            return _openai_error(exc.status_code, str(exc), "server_error")
        except Exception as exc:
            telemetry.finish_request(req_id, status="error", error=str(exc))
            raise
        telemetry.record_chunk(req_id, resp["choices"][0]["message"]["content"])
        telemetry.finish_request(req_id, status="done")
        return resp

    # ------------------------------------------------------------------
    # Router-native routes (namespaced under /router/* so they can never
    # collide with an Ollama route a client might call)
    # ------------------------------------------------------------------

    @app.get("/router/status")
    async def router_status() -> dict:
        return {
            "models": process_manager.describe_loaded(),
            "gpus": await gpu_status.read(),
        }

    @app.get("/router/requests")
    async def router_requests(request: Request, limit: int = 50) -> dict:
        require_control(request)
        return {"requests": telemetry.list_requests(limit=limit)}

    @app.get("/router/requests/{request_id}")
    async def router_request_detail(request_id: str, request: Request) -> dict:
        require_control(request)
        detail = telemetry.get_request(request_id)
        if detail is None:
            raise OllamaHTTPError(404, f"no such request {request_id!r}")
        return detail

    @app.get("/router/requests/{request_id}/stream")
    async def router_request_stream(request_id: str, request: Request):
        require_control(request)
        snapshot = telemetry.snapshot_and_subscribe(request_id)
        if snapshot is None:
            raise OllamaHTTPError(404, f"no such request {request_id!r}")
        detail, queue = snapshot

        async def event_stream():
            # Replay everything already recorded before this subscriber
            # existed, then follow the live queue -- snapshot_and_subscribe
            # took both atomically so nothing in between is missed or
            # duplicated.
            for chunk in detail["chunks"]:
                yield f"data: {json.dumps({'type': 'chunk', **chunk})}\n\n"
            if detail["status"] != "running":
                yield f"data: {json.dumps({'type': 'done', 'status': detail['status'], 'error': detail['error']})}\n\n"
                return
            while True:
                event = await queue.get()
                yield f"data: {json.dumps(event)}\n\n"
                if event["type"] == "done":
                    break

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/router/requests/clear")
    async def router_requests_clear(request: Request) -> dict:
        """Dashboard "Clear History" button -- drops every record from
        Telemetry's in-memory ring buffer (past sessions only). Does NOT
        touch the on-disk JSONL audit log (logs/telemetry.jsonl) -- that's
        the durable copy, a separate concern from what the dashboard
        happens to be showing right now. A distinct POST route rather
        than DELETE on /router/requests: this clears the ring buffer, not
        any one addressable resource, and POST matches this repo's other
        state-changing router-native routes (pin/unpin/unload)."""
        require_control(request)
        cleared = telemetry.clear()
        return {"cleared": cleared}

    # The on-disk request log (logs/telemetry.jsonl and its rotated copies): size, and a cleanup that deletes it.
    # Deleting is gated like config edits (this machine only, or the admin token) -- it is the audit trail.
    def _require_admin(request: Request) -> None:
        guard = getattr(app.state, "admin_require", None)
        if guard is not None:
            guard(request)
            return
        host = request.client.host if request.client else ""
        if host not in ("127.0.0.1", "::1", "localhost", "testclient"):
            raise OllamaHTTPError(403, "deleting the request logs is only allowed from the router's own machine")

    @app.get("/router/logs")
    async def router_logs() -> dict:
        return telemetry.log_usage()

    @app.post("/router/logs/purge")
    async def router_logs_purge(request: Request) -> dict:
        _require_admin(request)
        return telemetry.purge_logs()

    @app.get("/router/metrics")
    async def router_metrics() -> PlainTextResponse:
        return PlainTextResponse(telemetry.metrics_prometheus())

    # ------------------------------------------------------------------
    # Configurations -- switch the box's ENTIRE active model set at
    # once (e.g. "default" narrator/import_a/import_b/embed <->
    # "coding" narrator/coding/embed), for the dashboard's configuration
    # dropdown. Distinct from /router/models/{name}/pin: pinning targets
    # one model, a configuration switch targets the whole declared set.
    # ------------------------------------------------------------------

    @app.get("/router/configurations")
    async def router_configurations() -> dict:
        return {
            "configurations": [
                {"name": name, "models": members}
                for name, members in router_config.configurations.items()
            ],
            "active": process_manager.active_configuration(),
            # Live progress of the most recent switch (None if none has
            # run yet) -- lets the dashboard poll THIS endpoint while a
            # POST .../activate is in flight on another connection and
            # show real per-model progress instead of a dead spinner
            # until the whole switch finishes. See ProcessManager.
            # activation_status's own docstring for the shape.
            "activation": process_manager.activation_status(),
        }

    @app.post("/router/configurations/{name}/activate")
    async def activate_configuration(name: str, request: Request) -> dict:
        require_control(request)
        try:
            return await process_manager.activate_configuration(name)
        except KeyError as exc:
            raise OllamaHTTPError(404, str(exc))
        except ProcessManagerError as exc:
            # A model in the target configuration failed to spawn/become
            # healthy -- whatever was torn down from the OLD configuration
            # is already gone (activate_configuration unloads before
            # loading), so the box is left with a partial new set rather
            # than silently still on the old one. Surfaced as a real
            # error rather than swallowed so the dashboard shows it.
            raise OllamaHTTPError(500, str(exc))

    # ------------------------------------------------------------------
    # Model pinning -- the "special interface" for keeping a specific
    # model loaded (or not) regardless of its router.yaml defaults.
    # Distinct from /router/status, which only reports currently-running
    # processes: /router/models lists every model router.yaml declares,
    # loaded or not, so a caller can pin-and-load one that isn't up yet.
    # ------------------------------------------------------------------

    @app.get("/router/models")
    async def router_models() -> dict:
        loaded_by_name = {m["model"]: m for m in process_manager.describe_loaded()}
        # name -> [aliases pointing at it], for display -- e.g. "narrator"
        # shows it also answers to "gemma4:e2b".
        aliases_by_target: dict[str, list[str]] = {}
        for alias, target in router_config.aliases.items():
            aliases_by_target.setdefault(target, []).append(alias)
        # member model name -> the one group it belongs to, if any (a
        # member is only ever in one group in the current design).
        group_by_member: dict[str, str] = {}
        for group_name, members in router_config.groups.items():
            for member in members:
                group_by_member[member] = group_name

        models = []
        for name, cfg in router_config.models.items():
            entry = {
                "model": name,
                "aliases": sorted(aliases_by_target.get(name, [])),
                "group": group_by_member.get(name),
                "loaded": name in loaded_by_name,
                "pinned": process_manager.is_pinned(name),
                "preload": cfg.preload,
                "always_on": cfg.always_on,
                # Lets the dashboard color-associate a pinned model with
                # the GPU chip(s) it actually runs on. "" is the CPU-only
                # sentinel (see ModelConfig.cuda_visible_devices' own
                # docstring) -- distinct from None/unset, which means
                # "not declared, GPU assignment unknown to this config".
                "cuda_visible_devices": cfg.cuda_visible_devices,
                # Which real GGUF a router.yaml role name (e.g. "import_a")
                # actually answers to (e.g. phi-4-Q4_K.gguf) -- router.yaml
                # is free to name roles by purpose rather than by model, so
                # this is otherwise invisible from the dashboard alone.
                "gguf": cfg.gguf,
            }
            if name in loaded_by_name:
                loaded = loaded_by_name[name]
                entry["base_url"] = loaded["base_url"]
                entry["idle_for_seconds"] = loaded["idle_for_seconds"]
                entry["idle_timeout_seconds"] = loaded["idle_timeout_seconds"]
                # loaded=true but healthy=false means the process exists
                # but hasn't passed its first /health check yet -- still
                # loading weights, not able to serve a request. See
                # ServerHandle.healthy's own docstring in
                # router/process_manager.py.
                entry["healthy"] = loaded["healthy"]
            models.append(entry)
        return {"models": models}

    def _group_detail(name: str, members: list[str]) -> dict:
        loaded_by_name = {m["model"]: m for m in process_manager.describe_loaded()}
        return {
            "group": name,
            "count": len(members),
            "members": [
                {
                    "model": member,
                    "loaded": member in loaded_by_name,
                    "in_flight": telemetry.in_flight_count(member),
                }
                for member in members
            ],
        }

    @app.get("/router/groups")
    async def router_groups() -> dict:
        """Every load-balancer group router.yaml declares, with each
        member's live in-flight request count -- the same data
        router/load_balancer.py's picker itself uses, surfaced so a
        caller (a human watching the dashboard, or an adaptive client
        like the client application's import pipeline discovering how many workers to
        run) can see it without guessing. Deliberately under /router/*,
        not the Ollama-compatible surface -- a real Ollama client would
        never call this and doesn't need to; it's the "out-of-band
        signal" a caller that DOES know about this router can choose to
        use, kept fully separate from the Ollama-shaped request/response
        path so nothing about Ollama compatibility depends on it."""
        return {
            "groups": [
                _group_detail(name, members)
                for name, members in router_config.groups.items()
            ]
        }

    @app.get("/router/groups/{group_name}")
    async def router_group_detail(group_name: str) -> dict:
        members = router_config.groups.get(group_name)
        if members is None:
            raise OllamaHTTPError(404, f"no such group '{group_name}'")
        return _group_detail(group_name, members)

    @app.post("/router/models/{model_name}/pin")
    async def pin_model(model_name: str, request: Request) -> dict:
        """Pin `model_name` (protect it from idle eviction) and load it
        now if it isn't already running. This is the runtime override
        for "keep this specific model loaded" -- no router.yaml edit or
        restart needed. `model_name` may be an alias."""
        require_control(request)
        canonical = router_config.resolve(model_name)
        try:
            process_manager.pin(canonical)
        except KeyError as exc:
            raise OllamaHTTPError(404, str(exc))
        await _resolve(canonical)  # loads it now; already Ollama-error-shaped on failure
        return {"model": canonical, "pinned": True, "loaded": True}

    @app.post("/router/models/{model_name}/unpin")
    async def unpin_model(model_name: str, request: Request) -> dict:
        """Stop protecting `model_name` from idle eviction. Does not kill
        it immediately -- see ProcessManager.unpin. Use .../unload for an
        immediate kill. `model_name` may be an alias."""
        require_control(request)
        canonical = router_config.resolve(model_name)
        if canonical not in router_config.models:
            raise OllamaHTTPError(404, f"model '{model_name}' not found, try pulling it first")
        process_manager.unpin(canonical)
        return {"model": canonical, "pinned": False, "loaded": process_manager.get_loaded(canonical) is not None}

    @app.post("/router/models/{model_name}/unload")
    async def unload_model(model_name: str, request: Request) -> dict:
        """Kill `model_name` right now if it's running, regardless of pin
        state -- the explicit "I want this out of VRAM immediately"
        action, distinct from unpin (which only stops protecting it from
        the *next* idle-eviction pass). `model_name` may be an alias."""
        require_control(request)
        canonical = router_config.resolve(model_name)
        if canonical not in router_config.models:
            raise OllamaHTTPError(404, f"model '{model_name}' not found, try pulling it first")
        was_loaded = await process_manager.unload(canonical)
        return {"model": canonical, "loaded": False, "was_loaded": was_loaded, "pinned": process_manager.is_pinned(canonical)}

    # ------------------------------------------------------------------
    # Dashboard (Phase 4) -- static files, mounted at "/" so visiting the
    # router's own port shows it. Registered last: every route above is
    # matched first, so this mount only ever catches paths none of them
    # claimed -- it can never shadow /api/* or /router/*. Fails open like
    # the client application's own TTS feature does -- a missing dashboard directory
    # (e.g. a stripped-down deploy) just means "/" 404s, nothing else
    # breaks.
    # ------------------------------------------------------------------
    if dashboard_dir is not None and dashboard_dir.is_dir():
        app.mount("/", StaticFiles(directory=dashboard_dir, html=True), name="dashboard")
    else:
        logger.info("dashboard directory %s not found -- serving API only, no UI at /", dashboard_dir)

    return app
