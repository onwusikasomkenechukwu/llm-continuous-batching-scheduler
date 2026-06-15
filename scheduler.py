"""
scheduler.py — continuous batching scheduler.

Design:
  - Iteration-level scheduling: requests join/leave the batch every tick.
  - KV memory: admission reserves full-prompt KV blocks to prevent cap breach
    during chunked prefill.
  - Fairness: per-user KV cap limits each user to MAX_KV_BLOCKS/(2*n_users)
    when multiple users compete; admission order driven by per-user admit count.
  - Preemption: when a less-served user is blocked by global KV pressure, the
    scheduler evicts one request from the most over-represented user. Evicted
    requests are preserved and re-admitted with priority on the next tick.
  - Chunked prefill: prompts >64 tokens are split into 64-token chunks across
    successive ticks; tokens discarded until full prompt is prefilled.
  - EOS: detected per request; removed from the batch in the same tick.
"""

import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from inference_stub import (
    EOS_TOKEN,
    KV_BLOCK_TOKENS,
    MAX_KV_BLOCKS,
    Request,
    forward,
    kv_blocks_for,
)

PREFILL_CHUNK = 64


@dataclass
class _InFlight:
    request: Request
    prefill_offset: int = 0   # prompt tokens processed so far
    prefill_done: bool = False

    @property
    def kv_blocks(self) -> int:
        if self.prefill_done:
            return kv_blocks_for(self.request)
        # Reserve full prompt KV on admission so the cap is never breached
        # as prefill_offset grows tick by tick.
        return max(1, math.ceil(len(self.request.prompt) / KV_BLOCK_TOKENS))


class Scheduler:
    def __init__(self) -> None:
        self._waiting: deque[Request] = deque()
        self._evicted: list[_InFlight] = []   # preempted; resume on re-admission
        self._inflight: list[_InFlight] = []
        # Per-user admit count: lower count → higher admission priority.
        self._user_admit_count: dict[str, int] = defaultdict(int)
        self._completed: list[Request] = []
        self._tick_count: int = 0
        self._busy_ticks: int = 0
        self._start_time: float = time.monotonic()

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def submit(self, request: Request) -> None:
        # Always stamp with real clock so started_at/completed_at (also
        # time.monotonic()) are on the same scale as submitted_at.
        request.submitted_at = time.monotonic()
        self._waiting.append(request)

    def tick(self) -> list[Request]:
        self._try_admit()
        self._tick_count += 1

        if not self._inflight:
            return []

        self._busy_ticks += 1
        tokens = forward([f.request for f in self._inflight])

        finished: list[Request] = []
        still: list[_InFlight] = []

        for f, tok in zip(self._inflight, tokens):
            req = f.request

            if not f.prefill_done:
                # Advance by one chunk; discard the token (prefill phase).
                f.prefill_offset += min(PREFILL_CHUNK, len(req.prompt) - f.prefill_offset)
                if f.prefill_offset >= len(req.prompt):
                    f.prefill_done = True
                still.append(f)
                continue

            # Decode phase: record time-to-first-token on first decode tick.
            if req.started_at is None:
                req.started_at = time.monotonic()

            if tok == EOS_TOKEN:
                req.completed_at = time.monotonic()
                finished.append(req)
            elif len(req.generated) + 1 >= req.max_tokens:
                req.generated.append(tok)
                req.completed_at = time.monotonic()
                finished.append(req)
            else:
                req.generated.append(tok)
                still.append(f)

        self._inflight = still
        self._completed.extend(finished)
        if finished:
            self._try_admit()
        return finished

    def has_active(self) -> bool:
        return bool(self._inflight or self._waiting or self._evicted)

    def metrics(self) -> dict:
        elapsed = time.monotonic() - self._start_time
        total_tokens = sum(len(r.generated) for r in self._completed)
        latencies = [
            r.completed_at - r.submitted_at
            for r in self._completed
            if r.completed_at is not None and r.submitted_at is not None
        ]
        avg_lat = float(np.mean(latencies)) if latencies else 0.0
        p99_lat = float(np.percentile(latencies, 99)) if latencies else 0.0
        gpu_util = self._busy_ticks / self._tick_count if self._tick_count > 0 else 0.0

        # Per-user TTFT: time from submitted_at to started_at (first decode token).
        user_ttft: dict[str, list[float]] = defaultdict(list)
        for r in self._completed:
            if r.started_at is not None and r.submitted_at is not None:
                user_ttft[r.user_id].append(r.started_at - r.submitted_at)
        per_user_median_ttft = {
            uid: float(np.median(vals))
            for uid, vals in user_ttft.items()
        }

        return {
            "throughput_tokens_per_sec": total_tokens / elapsed if elapsed > 0 else 0.0,
            "avg_latency_s": avg_lat,
            "p99_latency_s": p99_lat,
            "gpu_utilization": gpu_util,
            "per_user_median_ttft_s": per_user_median_ttft,
        }

    # ------------------------------------------------------------------ #
    #  Internals                                                           #
    # ------------------------------------------------------------------ #

    def _total_kv(self) -> int:
        return sum(f.kv_blocks for f in self._inflight)

    def _try_admit(self) -> None:
        """
        Three-phase admission:

        Phase 1 — Re-admit evicted requests.
          Evicted requests have work-in-progress (generated tokens, prefill
          offset) and bypass the per-user cap; they only respect the global cap.
          This guarantees forward progress for every request.

        Phase 2 — Admit new waiting requests (fair round-robin).
          Each user is limited to MAX_KV_BLOCKS/(2*n_users) KV blocks when
          multiple users compete.  Admission order is ascending admit count so
          the least-served user always gets the next slot.

        Phase 3 — Preempt if a less-served user is blocked by global KV.
          At most one eviction per call to bound churn.  The evicted request
          goes to _evicted and is re-admitted in the next Phase 1.
        """
        # ── Phase 1: Re-admit evicted (priority; bypass per-user cap) ────────
        still_evicted: list[_InFlight] = []
        for f in sorted(self._evicted, key=lambda f: self._user_admit_count[f.request.user_id]):
            if self._total_kv() + f.kv_blocks <= MAX_KV_BLOCKS:
                self._inflight.append(f)
            else:
                still_evicted.append(f)
        self._evicted = still_evicted

        if not self._waiting:
            return

        # ── Phase 2: Admit new waiting requests ──────────────────────────────
        active_users: set[str] = (
            {f.request.user_id for f in self._inflight}
            | {r.user_id for r in self._waiting}
        )
        per_user_kv_cap = (
            max(MAX_KV_BLOCKS // (len(active_users) * 2), MAX_KV_BLOCKS // 4)
            if len(active_users) > 1
            else MAX_KV_BLOCKS
        )

        user_kv: dict[str, int] = defaultdict(int)
        for f in self._inflight:
            user_kv[f.request.user_id] += f.kv_blocks

        user_queues: dict[str, list[Request]] = defaultdict(list)
        for req in self._waiting:
            user_queues[req.user_id].append(req)
        for q in user_queues.values():
            q.sort(key=lambda r: r.submitted_at)

        admitted_ids: set[str] = set()
        changed = True
        while changed:
            changed = False
            for uid in sorted(user_queues, key=lambda u: self._user_admit_count[u]):
                if not user_queues[uid]:
                    continue
                req = user_queues[uid][0]
                needed = max(1, math.ceil(len(req.prompt) / KV_BLOCK_TOKENS))
                if user_kv[uid] + needed > per_user_kv_cap:
                    continue
                if self._total_kv() + needed > MAX_KV_BLOCKS:
                    continue
                user_queues[uid].pop(0)
                self._user_admit_count[uid] += 1
                user_kv[uid] += needed
                self._inflight.append(
                    _InFlight(
                        request=req,
                        prefill_offset=0,
                        prefill_done=len(req.prompt) <= PREFILL_CHUNK,
                    )
                )
                admitted_ids.add(req.request_id)
                changed = True

        if admitted_ids:
            self._waiting = deque(
                r for r in self._waiting if r.request_id not in admitted_ids
            )

        # ── Phase 3: Preempt once if a less-served user is blocked ───────────
        self._try_preempt()

    def _try_preempt(self) -> None:
        """
        If a waiting request cannot fit due to the global KV cap, and the
        blocking inflight request belongs to a more-served user, evict it.

        Selection criteria:
          - waiting candidate: lowest admit-count user whose request would fit
            globally after eviction.
          - eviction target: highest admit-count inflight user with largest KV
            footprint, strictly more served than the waiting candidate's user.

        At most one eviction per call; the evicted _InFlight is preserved
        (including generated tokens and prefill offset) in _evicted.
        """
        if not self._inflight:
            return

        for req in sorted(self._waiting, key=lambda r: self._user_admit_count[r.user_id]):
            needed = max(1, math.ceil(len(req.prompt) / KV_BLOCK_TOKENS))
            # Only preempt when global KV is the bottleneck (not per-user cap).
            if self._total_kv() + needed <= MAX_KV_BLOCKS:
                continue

            waiting_count = self._user_admit_count[req.user_id]

            # Best eviction candidate: most over-represented user, largest KV.
            # Restrict to decode-phase only — evicting mid-prefill wastes the
            # prefill compute already spent on that request.
            candidate = max(
                (
                    f for f in self._inflight
                    if f.prefill_done
                    and self._user_admit_count[f.request.user_id] > waiting_count
                ),
                key=lambda f: (
                    self._user_admit_count[f.request.user_id],
                    f.kv_blocks,
                ),
                default=None,
            )
            if candidate is None:
                continue
            if self._total_kv() - candidate.kv_blocks + needed > MAX_KV_BLOCKS:
                continue  # even after eviction the request won't fit

            self._inflight.remove(candidate)
            self._evicted.append(candidate)
            return  # one preemption per call to bound churn
