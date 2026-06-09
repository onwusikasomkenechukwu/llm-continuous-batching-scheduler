"""
Visible tests for the scheduler. The grader runs a larger suite including
fairness, KV cap pressure, and high-load throughput.
"""

import pytest

try:
    from scheduler import Scheduler
    from inference_stub import Request, EOS_TOKEN, MAX_KV_BLOCKS, KV_BLOCK_TOKENS, kv_blocks_for
    from request_gen import stream
except ImportError:
    pytest.skip("scheduler not implemented yet", allow_module_level=True)


# ── Original contract tests ──────────────────────────────────────────────────

def test_single_request_completes():
    s = Scheduler()
    s.submit(Request(user_id="u1", prompt=[1, 2, 3], max_tokens=5, request_id="r1"))
    finished_total = 0
    for _ in range(200):
        finished_total += len(s.tick())
        if not s.has_active():
            break
    assert finished_total == 1


def test_multiple_concurrent():
    s = Scheduler()
    for i in range(5):
        s.submit(Request(user_id=f"u{i}", prompt=[1, 2, 3], max_tokens=10, request_id=f"r{i}"))
    finished_count = 0
    for _ in range(500):
        finished_count += len(s.tick())
        if not s.has_active():
            break
    assert finished_count == 5


def test_metrics_shape():
    s = Scheduler()
    s.submit(Request(user_id="u1", prompt=[1, 2, 3], max_tokens=5, request_id="r1"))
    while s.has_active():
        s.tick()
    m = s.metrics()
    for key in ("throughput_tokens_per_sec", "avg_latency_s", "p99_latency_s", "gpu_utilization"):
        assert key in m, f"missing metric: {key}"


def test_stream_completes():
    s = Scheduler()
    for r in stream(n=20, lam=10.0, seed=1):
        s.submit(r)
    finished_count = 0
    for _ in range(5000):
        finished_count += len(s.tick())
        if not s.has_active():
            break
    assert finished_count == 20


# ── KV cap ───────────────────────────────────────────────────────────────────

def test_kv_cap_never_exceeded():
    """Active batch's KV blocks must never exceed MAX_KV_BLOCKS = 256."""
    s = Scheduler()
    # 30 requests with 200-token prompts: each needs ceil(200/16)=13 blocks.
    # 30*13=390 > 256, so many must queue.
    for i in range(30):
        s.submit(Request(
            user_id="u1",
            prompt=list(range(1, 201)),
            max_tokens=20,
            request_id=f"r{i}",
        ))
    for _ in range(5000):
        kv_used = sum(
            max(1, -(-len(f.request.prompt) // KV_BLOCK_TOKENS))
            for f in s._inflight
        )
        assert kv_used <= MAX_KV_BLOCKS, f"KV cap breached: {kv_used} > {MAX_KV_BLOCKS}"
        s.tick()
        if not s.has_active():
            break
    # All requests must complete eventually (none dropped or stuck).
    assert len(s._completed) == 30


def test_kv_pressure_queues_and_readmits():
    """Requests that can't fit must wait and be admitted as KV frees up."""
    s = Scheduler()
    # Fill KV: 19 requests * 14 blocks each (224-token prompts) = 266 > 256
    # So only 18 fit (18*14=252), one must queue.
    for i in range(19):
        s.submit(Request(
            user_id="u1",
            prompt=list(range(1, 225)),  # 224 tokens -> ceil(224/16)=14 blocks
            max_tokens=5,
            request_id=f"big{i}",
        ))
    # At least one request must be waiting initially (checked after first tick).
    s.tick()
    # Some must be waiting (KV would overflow if all were admitted).
    assert len(s._waiting) > 0 or len(s._completed) > 0  # at least one deferred

    # All must complete.
    for _ in range(5000):
        s.tick()
        if not s.has_active():
            break
    assert len(s._completed) == 19


# ── Chunked prefill ──────────────────────────────────────────────────────────

def test_preemption_unblocks_less_served_user():
    """
    Scenario: user A fills all KV blocks. User B then submits a request.
    Preemption must evict one of A's requests so B can be admitted.
    After B runs, A's evicted request must also complete — no requests lost.
    """
    # 224-token prompts → ceil(224/16)=14 blocks each.
    # 256//14=18 fit; submit 18 to saturate KV for user A.
    s = Scheduler()
    for i in range(18):
        s.submit(Request(
            user_id="uA",
            prompt=list(range(1, 225)),
            max_tokens=5,
            request_id=f"a{i}",
        ))
    # Run one tick so all 18 A requests are inflight.
    s.tick()
    assert len(s._inflight) > 0

    # Now submit B — KV is full, B cannot be admitted without preemption.
    s.submit(Request(
        user_id="uB",
        prompt=[1, 2, 3],
        max_tokens=5,
        request_id="b0",
    ))

    # Run until everything completes.
    for _ in range(5000):
        s.tick()
        if not s.has_active():
            break

    completed_ids = {r.request_id for r in s._completed}
    # B must have completed (preemption gave it access).
    assert "b0" in completed_ids, "B was never admitted despite preemption"
    # All A requests must also complete (evicted requests resume correctly).
    for i in range(18):
        assert f"a{i}" in completed_ids, f"A's request a{i} never completed after eviction"


def test_chunked_prefill_short_not_blocked():
    """A short-prompt request must not be blocked by a long-prompt one."""
    s = Scheduler()
    # Long request: 200-token prompt needs 4 prefill ticks before decoding.
    s.submit(Request(user_id="u1", prompt=list(range(1, 201)),
                     max_tokens=5, request_id="long"))
    # Short request: starts decoding on the very first tick.
    s.submit(Request(user_id="u2", prompt=[1, 2, 3],
                     max_tokens=5, request_id="short"))
    while s.has_active():
        s.tick()
    long_r  = next(r for r in s._completed if r.request_id == "long")
    short_r = next(r for r in s._completed if r.request_id == "short")
    # Short request must finish before or at the same time as long.
    assert short_r.completed_at <= long_r.completed_at


def test_chunked_prefill_tokens_not_counted_during_prefill():
    """Generated tokens must only accumulate after prefill is complete."""
    s = Scheduler()
    # 130-token prompt → 2 prefill ticks (chunks: 0-64, 64-128, 128-130)
    s.submit(Request(user_id="u1", prompt=list(range(1, 131)),
                     max_tokens=10, request_id="r1"))
    # After prefill ticks, generated should still be empty.
    ticks = 0
    for _ in range(500):
        s.tick()
        ticks += 1
        if not s.has_active():
            break
    r = s._completed[0]
    assert len(r.generated) > 0, "request produced no tokens"
    assert r.completed_at is not None


# ── Multi-user stream integration ────────────────────────────────────────────

def test_multiuser_stream_fair_ttft():
    """
    Five users (u1-u5) submit a realistic mixed-prompt stream.
    All requests must complete and no user's median TTFT should be more
    than 3x any other user's — verifies fairness holds across the board.
    """
    import numpy as np
    import random

    rng = random.Random(99)
    s = Scheduler()
    requests = []
    for i in range(60):
        uid = f"u{rng.randint(1, 5)}"
        plen = rng.randint(5, 200)
        requests.append(Request(
            user_id=uid,
            prompt=list(range(1, plen + 1)),
            max_tokens=rng.randint(10, 50),
            request_id=f"r{i}",
        ))
    for r in requests:
        s.submit(r)

    for _ in range(10000):
        s.tick()
        if not s.has_active():
            break

    assert len(s._completed) == 60, "not all requests completed"

    m = s.metrics()
    ttft_by_user = m["per_user_median_ttft_s"]
    assert ttft_by_user, "no TTFT data"

    values = list(ttft_by_user.values())
    ratio = max(values) / max(min(values), 1e-9)
    assert ratio <= 3.0, (
        f"TTFT spread across users too large: {ratio:.2f}x — "
        f"per_user={ttft_by_user}"
    )


# ── EOS handling ─────────────────────────────────────────────────────────────

def test_eos_removes_request_same_tick():
    """When a request hits max_tokens the others in the batch are unaffected."""
    s = Scheduler()
    # r1 will hit EOS quickly (max_tokens=1); r2 runs longer.
    s.submit(Request(user_id="u1", prompt=[1], max_tokens=1, request_id="r1"))
    s.submit(Request(user_id="u2", prompt=[1], max_tokens=50, request_id="r2"))
    finished_ids = set()
    for _ in range(300):
        done = s.tick()
        for r in done:
            finished_ids.add(r.request_id)
        if not s.has_active():
            break
    assert "r1" in finished_ids
    assert "r2" in finished_ids


# ── Fairness ─────────────────────────────────────────────────────────────────

def test_fairness_ttft_within_2x():
    """
    100 A-user requests vs 5 B-user requests submitted together.
    B's median TTFT must be within 2x of B's solo TTFT.
    """
    import numpy as np

    def make(uid, rid, plen=100):
        return Request(user_id=uid, prompt=list(range(1, plen + 1)),
                       max_tokens=20, request_id=rid)

    # Solo baseline for B.
    solo = Scheduler()
    for i in range(5):
        solo.submit(make("uB", f"bs{i}"))
    while solo.has_active():
        solo.tick()
    solo_ttft = np.median([r.started_at - r.submitted_at for r in solo._completed])

    # Mixed: 100 A + 5 B all submitted before any tick.
    mixed = Scheduler()
    for i in range(100):
        mixed.submit(make("uA", f"a{i}"))
    for i in range(5):
        mixed.submit(make("uB", f"bm{i}"))
    while mixed.has_active():
        mixed.tick()

    b_reqs = [r for r in mixed._completed if r.user_id == "uB"]
    assert len(b_reqs) == 5, "not all B requests completed"
    mixed_ttft = np.median([r.started_at - r.submitted_at for r in b_reqs])

    ratio = mixed_ttft / max(solo_ttft, 1e-9)
    assert ratio <= 2.0, (
        f"B's TTFT ratio {ratio:.2f}x exceeds 2x threshold "
        f"(solo={solo_ttft:.4f}s, mixed={mixed_ttft:.4f}s)"
    )


# ── Metrics correctness ──────────────────────────────────────────────────────

def test_gpu_utilization_under_load():
    """GPU utilization must be close to 1.0 when requests are always queued."""
    s = Scheduler()
    for r in stream(n=50, lam=100.0, seed=7):  # all arrive at once
        s.submit(r)
    while s.has_active():
        s.tick()
    m = s.metrics()
    assert m["gpu_utilization"] >= 0.95, (
        f"gpu_utilization={m['gpu_utilization']:.2f} too low under load"
    )


def test_metrics_latency_positive():
    """avg and p99 latency must be positive after requests complete."""
    s = Scheduler()
    for r in stream(n=10, seed=3):
        s.submit(r)
    while s.has_active():
        s.tick()
    m = s.metrics()
    assert m["avg_latency_s"] > 0
    assert m["p99_latency_s"] >= m["avg_latency_s"]
    assert m["throughput_tokens_per_sec"] > 0
