# Batch

*A continuous-batching scheduler for shared-GPU LLM inference.*

When many people share one GPU running a language model, someone has to decide whose request runs next. The simple answer is to collect a batch, run it to completion, then start another. It wastes the GPU: one long answer holds up every short one beside it.

This scheduler decides again at every step. After each model iteration, finished requests leave and waiting ones take their place. That is continuous batching (also called iteration-level or in-flight batching), the technique behind most modern LLM servers. On top of it, this project adds memory limits, chunked prompts, and fairness between users, so one heavy user can't crowd out everyone else.

The GPU is simulated, so everything runs on a laptop.

## Quick start

Python 3.11 or newer.

```bash
pip install -r requirements.txt
python -m pytest tests -q      # 14 tests, about 10 seconds
```

```python
import request_gen
from scheduler import Scheduler

sched = Scheduler()
for request in request_gen.stream(n=50):
    sched.submit(request)

while sched.has_active():
    finished = sched.tick()    # one model iteration; returns requests that just finished

print(sched.metrics())
```

## Interface

| Method | What it does |
|---|---|
| `submit(request)` | Queues a request and returns immediately |
| `tick()` | Runs one model iteration; returns the requests that finished |
| `has_active()` | True while anything is running, waiting or evicted |
| `metrics()` | Throughput, average and p99 latency, GPU utilization, and each user's median time to first token |

## How it works

### Memory

A running request holds KV cache, the model's working memory for the tokens it has seen. The simulated GPU has 256 blocks of 16 tokens each. A request is admitted only if its whole prompt fits in what's left, even if the prompt will be processed in pieces. Reserving it up front means a half-processed prompt never runs out of room.

### Long prompts

Prompts over 64 tokens are processed in chunks of 64, one chunk per tick. Requests already generating keep generating in between, so a long prompt doesn't stall short ones. The model's output during this phase is discarded; real tokens start once the full prompt is in.

### Fairness

With a single user, they get the whole GPU. With two or more, new requests are admitted under two rules:

- **A cap.** No user is admitted beyond 64 blocks, a quarter of the memory.
- **Least-served first.** The next slot goes to the user who has been admitted the fewest times.

The fairness test puts 100 requests from user A against 5 from user B, all submitted together. B's median time to first token must stay within 2x of what B would see alone. Over five runs it came out between 1.2x and 1.9x.

### Preemption

If a less-served user is blocked because memory is full, the scheduler evicts one request from the most-served user. The evicted request keeps its generated tokens and resumes later, so no work is lost. Only requests that have finished their prompt can be evicted, and at most one is evicted per scheduling pass.

### Time

`submit()` always stamps the request with the real clock and overwrites any existing timestamp. `request_gen` writes simulated times like `0.001`; mixing those with real ones would corrupt every latency figure.

### Metrics

| Metric | Definition |
|---|---|
| `throughput_tokens_per_sec` | Generated tokens / elapsed time |
| `avg_latency_s`, `p99_latency_s` | Submission to completion, over finished requests |
| `gpu_utilization` | Fraction of ticks with at least one request running |
| `per_user_median_ttft_s` | Median time to first generated token, per user |

## Known limitations

- **The memory cap covers prompts, not generated tokens.** Admission doesn't reserve space for a request's output, so usage can drift past the cap as answers grow: up to 270 blocks against a cap of 256 in stress runs of 60 long-prompt requests.
- **Preemption helps small requests more than large ones.** Evicted requests get first claim on free memory, so they often retake their slot before the blocked user's request gets in. In a simulated test, a 3-token request got in sooner with preemption; 100- and 224-token requests did not.
- **The GPU is a stub.** Each iteration takes 5 ms plus 1 ms per request, whatever the chunk size, and tokens are random. The numbers here describe the scheduling, not real hardware.

## Files

| File | What |
|---|---|
| `scheduler.py` | The scheduler |
| `inference_stub.py` | The simulated GPU |
| `request_gen.py` | Random request streams with mixed lengths and users |
| `tests/test_scheduler.py` | Completion, memory, chunked prompts, preemption, fairness and metrics tests |

The project started from a coding exercise, which supplied the GPU stub, the request generator and four basic tests. The scheduler and the other ten tests are mine.
