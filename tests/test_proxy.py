"""End-to-end tests over real HTTP: fake vLLM <- switchboard <- client."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from .conftest import BASE_MODEL, SMOKE_YAML, LiveStack


def deploy(client: httpx.Client, uri: str, alias: str = "support") -> dict[str, Any]:
    response = client.post(
        "/admin/deploy",
        json={
            "adapter": "support-bot",
            "uri": uri,
            "alias": alias,
            "base_model": BASE_MODEL,
            "smoke_yaml": SMOKE_YAML,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def chat(model: str, *, stream: bool = False) -> dict[str, Any]:
    return {
        "model": model,
        "stream": stream,
        "messages": [{"role": "user", "content": "Where is my order?"}],
    }


def sse_events(raw: str) -> list[str]:
    return [line[len("data: ") :] for line in raw.splitlines() if line.startswith("data: ")]


def test_alias_is_rewritten_for_plain_requests(live: LiveStack) -> None:
    with httpx.Client(base_url=live.url) as client:
        deploy(client, "/adapters/support/v1")
        response = client.post("/v1/chat/completions", json=chat("support"))
        assert response.status_code == 200
        assert response.headers["x-switchboard-target"] == "support-bot@v1"
        body = response.json()
        assert body["model"] == "support-bot@v1"
        assert "served by support-bot@v1" in body["choices"][0]["message"]["content"]

        completion = client.post("/v1/completions", json={"model": "support", "prompt": "hi"})
        assert completion.json()["choices"][0]["text"].startswith("Happy to help")


def test_streaming_passthrough(live: LiveStack) -> None:
    with httpx.Client(base_url=live.url) as client:
        deploy(client, "/adapters/support/v1")
        with client.stream("POST", "/v1/chat/completions", json=chat("support", stream=True)) as r:
            assert r.status_code == 200
            assert r.headers["content-type"].startswith("text/event-stream")
            raw = "".join(r.iter_text())
    events = sse_events(raw)
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == "Happy to help with that! (served by support-bot@v1)"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_models_lists_aliases_and_passthrough_names(live: LiveStack) -> None:
    with httpx.Client(base_url=live.url) as client:
        deploy(client, "/adapters/support/v1")
        ids = {m["id"]: m for m in client.get("/v1/models").json()["data"]}
        assert ids["support"]["root"] == "support-bot@v1"
        assert ids["support"]["parent"] == BASE_MODEL
        assert {BASE_MODEL, "support-bot@v1"} <= set(ids)

        # Base model and pinned versions are forwarded untouched.
        pinned = client.post("/v1/chat/completions", json=chat("support-bot@v1"))
        assert pinned.headers["x-switchboard-target"] == "support-bot@v1"
        assert client.post("/v1/chat/completions", json=chat(BASE_MODEL)).status_code == 200
        unknown = client.post("/v1/chat/completions", json=chat("nope"))
        assert unknown.status_code == 404
        assert "does not exist" in unknown.json()["error"]["message"]


def test_proxy_guards(live: LiveStack) -> None:
    with httpx.Client(base_url=live.url) as client:
        blocked = client.post("/v1/load_lora_adapter", json={"lora_name": "x", "lora_path": "/x"})
        assert blocked.status_code == 404
        assert client.post("/v1/chat/completions", content=b"{oops").status_code == 400
        assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 400
        assert client.post("/v1/chat/completions", json=[1, 2]).status_code == 400
    assert live.fake.load_calls == []


def test_admin_api_errors_are_structured(live: LiveStack) -> None:
    with httpx.Client(base_url=live.url) as client:
        deploy(client, "/adapters/support/v1")
        failed = client.post(
            "/admin/deploy",
            json={
                "adapter": "support-bot",
                "uri": "/adapters/v2-broken",
                "alias": "support",
                "smoke_yaml": SMOKE_YAML,
            },
        )
        assert failed.status_code == 422
        error = failed.json()["error"]
        assert error["code"] == "smoke_failed"
        assert not error["details"]["report"]["passed"]

        bad_yaml = client.post(
            "/admin/deploy",
            json={"adapter": "support-bot", "version": 1, "smoke_yaml": "tests: [{name: x}]"},
        )
        assert bad_yaml.status_code == 422

        no_smoke = client.post("/admin/deploy", json={"adapter": "support-bot", "version": 1})
        assert no_smoke.status_code == 422
        assert client.post("/admin/aliases/nope/rollback").status_code == 404
        assert client.post("/admin/aliases/support/rollback").status_code == 409

        history = client.get("/admin/history", params={"alias": "support"}).json()
        assert [e["type"] for e in history] == ["promote"]
        metrics = client.get("/metrics").text
        assert 'lsb_rollout_events_total{adapter="support-bot",event="smoke_fail"} 1.0' in metrics
        assert "lsb_alias_flip_seconds_bucket" in metrics


@pytest.mark.parametrize("stream", [True, False])
async def test_zero_failed_requests_during_flips(live: LiveStack, stream: bool) -> None:
    """Hammer the alias while flipping it back and forth; nothing may fail."""
    # keep_loaded=1 would unload the idle version after its drain delay; keep both loaded
    # so this test measures pure flips (reloads are covered elsewhere).
    live.app.state.settings.auto_gc = False
    async with httpx.AsyncClient(base_url=live.url, timeout=30) as client:
        for n in (1, 2):
            r = await client.post(
                "/admin/deploy",
                json={
                    "adapter": "support-bot",
                    "uri": f"/adapters/support/v{n}",
                    "alias": "support",
                    "base_model": BASE_MODEL,
                    "smoke_yaml": SMOKE_YAML,
                },
            )
            assert r.status_code == 200, r.text
        await client.post("/admin/aliases/support/promote", json={"version": 1})
        await client.post("/admin/aliases/support/promote", json={"version": 2})

        seen: dict[str, int] = {}
        failures: list[str] = []

        async def one_request() -> None:
            try:
                if stream:
                    async with client.stream(
                        "POST", "/v1/chat/completions", json=chat("support", stream=True)
                    ) as r:
                        raw = "".join([c async for c in r.aiter_text()])
                        ok = r.status_code == 200 and sse_events(raw)[-1] == "[DONE]"
                else:
                    r = await client.post("/v1/chat/completions", json=chat("support"))
                    ok = r.status_code == 200
                target = r.headers.get("x-switchboard-target", "?")
                seen[target] = seen.get(target, 0) + 1
                if not ok:
                    failures.append(f"{r.status_code} {target}")
            except httpx.HTTPError as exc:
                failures.append(repr(exc))

        async def flipper() -> None:
            for i in range(20):
                path = "rollback" if i % 2 == 0 else "promote"
                body = {} if path == "rollback" else {"version": 2}
                r = await client.post(f"/admin/aliases/support/{path}", json=body)
                assert r.status_code == 200, r.text
                await asyncio.sleep(0.01)

        await asyncio.gather(flipper(), *(one_request() for _ in range(200)))

    assert failures == []
    assert sum(seen.values()) == 200
    assert set(seen) <= {"support-bot@v1", "support-bot@v2"}


async def test_old_version_unloads_only_after_streams_drain(live: LiveStack) -> None:
    async with httpx.AsyncClient(base_url=live.url, timeout=30) as client:
        r = await client.post(
            "/admin/deploy",
            json={
                "adapter": "support-bot",
                "uri": "/adapters/support/v1",
                "alias": "support",
                "base_model": BASE_MODEL,
                "smoke_yaml": SMOKE_YAML,
            },
        )
        assert r.status_code == 200
        live.fake.token_delay_s = 0.1  # ~1s streams

        async def long_stream() -> tuple[int, str]:
            async with client.stream(
                "POST", "/v1/chat/completions", json=chat("support", stream=True)
            ) as resp:
                raw = "".join([c async for c in resp.aiter_text()])
                return resp.status_code, raw

        streams = [asyncio.create_task(long_stream()) for _ in range(5)]
        await asyncio.sleep(0.15)  # streams have started on v1
        r = await client.post(
            "/admin/deploy",
            json={
                "adapter": "support-bot",
                "uri": "/adapters/support/v2",
                "alias": "support",
                "smoke_yaml": SMOKE_YAML,
            },
        )
        assert r.status_code == 200
        await asyncio.sleep(0.4)  # past the 0.2s drain delay, streams still running
        assert "support-bot@v1" in live.fake.adapters
        status = (await client.get("/admin/status")).json()
        assert status["unloading"] == ["support-bot@v1"]

        results = await asyncio.gather(*streams)
        assert all(
            code == 200
            and "served by support-bot@v1"
            in "".join(
                json.loads(e)["choices"][0]["delta"].get("content", "")
                for e in sse_events(raw)[:-1]
            )
            for code, raw in results
        )

        for _ in range(100):
            if "support-bot@v1" not in live.fake.adapters:
                break
            await asyncio.sleep(0.02)
        assert sorted(live.fake.adapters) == ["support-bot@v2"]
        history = (await client.get("/admin/history", params={"adapter": "support-bot"})).json()
        assert history[0]["type"] == "unload"
        assert history[0]["detail"] == {"reason": "gc"}


def test_router_served_counter_unit() -> None:
    """Direct unit tests for TrafficRouter served counter semantics and idempotency."""
    from lora_switchboard.router import TrafficRouter

    router = TrafficRouter()
    assert router.served("unknown") == 0
    assert router.served("support") == 0

    router.set_route("support", "support-bot@v1")
    assert router.served("support") == 0

    # 1. Aliased lease does not increment counter on acquire, only on release
    lease1 = router.acquire("support")
    assert lease1.alias == "support"
    assert lease1.target == "support-bot@v1"
    assert router.inflight("support-bot@v1") == 1
    assert router.served("support") == 0
    lease1.release()
    assert router.served("support") == 1
    assert router.inflight("support-bot@v1") == 0

    # 2. Duplicate lease release is idempotent and does not increment again
    lease1.release()
    assert router.served("support") == 1
    assert router.inflight("support-bot@v1") == 0

    # 3. Direct unaliased model request does not increment alias counter
    direct_lease = router.acquire("Qwen/Base")
    assert direct_lease.alias is None
    direct_lease.release()
    assert router.served("support") == 1
    assert router.served("Qwen/Base") == 0

    # 4. Target promotion preserves accumulated alias count
    router.set_route("support", "support-bot@v2")
    lease2 = router.acquire("support")
    assert lease2.alias == "support"
    assert lease2.target == "support-bot@v2"
    lease2.release()
    assert router.served("support") == 2


def test_alias_served_counter_in_status_e2e(live: LiveStack) -> None:
    """E2E test verifying served_since_start in GET /admin/status across requests and flips."""
    with httpx.Client(base_url=live.url) as client:
        deploy(client, "/adapters/support/v1", alias="support")
        # Deploy a second alias pointing to the same adapter version to test isolation
        client.post(
            "/admin/aliases/billing/promote",
            json={"version": 1, "adapter": "support-bot"},
        )

        def get_served(alias_name: str) -> int:
            st = client.get("/admin/status").json()
            entry = next(
                (a for a in st["aliases"] if a["alias"]["name"] == alias_name),
                None,
            )
            assert entry is not None, f"alias {alias_name} not found in status"
            return entry["served_since_start"]

        # Initial counter is zero
        assert get_served("support") == 0
        assert get_served("billing") == 0

        # Multiple requests through 'support'
        for _ in range(3):
            resp = client.post("/v1/chat/completions", json=chat("support"))
            assert resp.status_code == 200

        assert get_served("support") == 3
        assert get_served("billing") == 0  # Isolation between aliases

        # Direct unaliased requests (base model & pinned version)
        r_base = client.post("/v1/chat/completions", json=chat(BASE_MODEL))
        assert r_base.status_code == 200
        r_pinned = client.post("/v1/chat/completions", json=chat("support-bot@v1"))
        assert r_pinned.status_code == 200

        # Neither alias counter changes
        assert get_served("support") == 3
        assert get_served("billing") == 0

        # One request through 'billing'
        r_bill = client.post("/v1/chat/completions", json=chat("billing"))
        assert r_bill.status_code == 200
        assert get_served("billing") == 1
        assert get_served("support") == 3

        # Version switching / promotion: deploy v2 and promote 'support'
        deploy(client, "/adapters/support/v2", alias="support")
        # Send 2 more requests through 'support' (now on v2)
        for _ in range(2):
            r = client.post("/v1/chat/completions", json=chat("support"))
            assert r.status_code == 200
            assert r.headers["x-switchboard-target"] == "support-bot@v2"

        # Counter persists and continues incrementing across flips
        assert get_served("support") == 5
        assert get_served("billing") == 1


async def test_alias_served_counter_failure_and_cancel_semantics() -> None:
    """Verify counter increments on lease release for timeouts, errors, and cancellations."""
    from lora_switchboard.metrics import Metrics
    from lora_switchboard.proxy import ProxyService
    from lora_switchboard.router import TrafficRouter
    from lora_switchboard.vllm import VLLMClient

    body = json.dumps({"model": "support"}).encode()
    metrics = Metrics()
    router = TrafficRouter(metrics)
    router.set_route("support", "support-bot@v1")
    rollout_stub: Any = None

    # 1. Pre-lease rejections (invalid JSON / blocked path) do not increment counter
    vllm_ok = VLLMClient(
        "http://fake",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"ok": True})),
    )
    proxy_ok = ProxyService(router, vllm_ok, rollout_stub, metrics)
    assert (await proxy_ok.forward("load_lora_adapter", body, {})).status_code == 404
    assert (await proxy_ok.forward("chat/completions", b"{bad", {})).status_code == 400
    assert router.served("support") == 0
    await vllm_ok.aclose()

    # 2. Upstream timeout (504) and transport error (502) release lease and increment counter
    for exc_factory, expected_status in (
        (lambda req: httpx.ReadTimeout("timeout", request=req), 504),
        (lambda req: httpx.ConnectError("down", request=req), 502),
    ):

        async def fail_handler(req: httpx.Request, make_exc: Any = exc_factory) -> httpx.Response:
            raise make_exc(req)

        vllm = VLLMClient("http://fake", transport=httpx.MockTransport(fail_handler))
        proxy = ProxyService(router, vllm, rollout_stub, metrics)
        resp = await proxy.forward("chat/completions", body, {})
        assert resp.status_code == expected_status
        assert router.inflight("support-bot@v1") == 0
        await vllm.aclose()
    assert router.served("support") == 2

    # 3. Upstream HTTP 500 drains through _relay, releases lease, and increments counter
    vllm_500 = VLLMClient(
        "http://fake",
        transport=httpx.MockTransport(lambda req: httpx.Response(500, json={"error": "boom"})),
    )
    proxy_500 = ProxyService(router, vllm_500, rollout_stub, metrics)
    resp_500 = await proxy_500.forward("chat/completions", body, {})
    assert resp_500.status_code == 500
    assert router.served("support") == 2  # Not incremented before stream body is consumed
    async for _ in resp_500.body_iterator:
        pass
    assert router.served("support") == 3
    assert router.inflight("support-bot@v1") == 0
    await vllm_500.aclose()

    # 4. Cancelled request during upstream send does not count until cancellation triggers release
    started = asyncio.Event()

    async def hanging_send(req: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.Event().wait()
        return httpx.Response(200)

    vllm_hang = VLLMClient("http://fake", transport=httpx.MockTransport(hanging_send))
    proxy_hang = ProxyService(router, vllm_hang, rollout_stub, metrics)
    task = asyncio.create_task(proxy_hang.forward("chat/completions", body, {}))
    await started.wait()
    assert router.inflight("support-bot@v1") == 1
    assert router.served("support") == 3
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert router.inflight("support-bot@v1") == 0
    assert router.served("support") == 4
    await vllm_hang.aclose()

    # 5. Cancelled streaming request mid-relay releases lease and increments counter
    chunk_sent = asyncio.Event()

    class HangingStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> Any:
            yield b"data: chunk\n\n"
            chunk_sent.set()
            await asyncio.Event().wait()

    vllm_stream = VLLMClient(
        "http://fake",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, stream=HangingStream())),
    )
    proxy_stream = ProxyService(router, vllm_stream, rollout_stub, metrics)
    stream_resp = await proxy_stream.forward("chat/completions", body, {})

    async def consume() -> None:
        async for _ in stream_resp.body_iterator:
            pass

    stream_task = asyncio.create_task(consume())
    await chunk_sent.wait()
    assert router.inflight("support-bot@v1") == 1
    assert router.served("support") == 4
    stream_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stream_task
    assert router.inflight("support-bot@v1") == 0
    assert router.served("support") == 5
    await vllm_stream.aclose()

    # 6. Prometheus metrics remain unchanged and record exact statuses
    prom_text = metrics.render().decode()
    assert 'lsb_proxy_requests_total{alias="support",status="timeout"' in prom_text
    assert 'lsb_proxy_requests_total{alias="support",status="unreachable"' in prom_text
    assert 'lsb_proxy_requests_total{alias="support",status="500"' in prom_text
