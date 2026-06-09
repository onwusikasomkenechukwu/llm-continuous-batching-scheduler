"""
scheduler.py — continuous batching scheduler.

Design:
  - Iteration-level scheduling: requests join/leave the batch every tick.
  - KV memory: admission reserves full-prompt KV blocks to prevent cap breach
    during chunked prefill.
  - Fairness: per-user admit count drives round-robin admission order so a
    high-volume user cannot starve low-volume users.
  - Chunked prefill: prompts >64 tokens are split into 64-token chunks across
    successive ticks; the request participates in forward() each tick but
    generated tokens are discarded until the full prompt is prefilled.
  - EOS: detected per request; removed from the batch in the same tick.
"""

import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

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
        if not request.submitted_at:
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
        return bool(self._inflight or self._waiting)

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
        Admit waiting requests in fair round-robin order across users.

        Per-user KV cap: when multiple users have demand, each user is limited
        to 1/(2*n_users) of MAX_KV_BLOCKS.  This prevents a high-volume user
        from saturating the batch and degrading TTFT for others.  When only
        one user has demand the full KV cap is available (maximum throughput).

        Admission order: users with fewer total admitted requests go first,
        ensuring under-served users always get the next available slot.
        """
        if not self._waiting:
            return

        # All users that currently have inflight or waiting requests.
        active_users: set[str] = (
            {f.request.user_id for f in self._inflight}
            | {r.user_id for r in self._waiting}
        )
        if len(active_users) > 1:
            per_user_kv_cap = MAX_KV_BLOCKS // (len(active_users) * 2)
        else:
            per_user_kv_cap = MAX_KV_BLOCKS

        # Snapshot per-user KV already in flight.
        user_kv: dict[str, int] = defaultdict(int)
        for f in self._inflight:
            user_kv[f.request.user_id] += f.kv_blocks

        # Group by user; sort each user's queue by arrival time.
        user_queues: dict[str, list[Request]] = defaultdict(list)
        for req in self._waiting:
            user_queues[req.user_id].append(req)
        for q in user_queues.values():
            q.sort(key=lambda r: r.submitted_at)

        admitted_ids: set[str] = set()
        changed = True
        while changed:
            changed = False
            # Visit users in ascending admit-count order so the least-served
            # user always gets the next available slot.
            for uid in sorted(user_queues, key=lambda u: self._user_admit_count[u]):
                if not user_queues[uid]:
                    continue
                req = user_queues[uid][0]
                needed = max(1, math.ceil(len(req.prompt) / KV_BLOCK_TOKENS))
                # Check both per-user cap and global KV cap.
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
