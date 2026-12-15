# Shared GPU Job Broker with Retrieval AI

Event-driven monolith: simulated clock (no real sleeps), SQLite persistence, FastAPI HTTP API, trace replay CLI, retrieval eval CLI.

---

## Requirements covered

| Area | Status |
|---|---|
| Job submit + idempotency | Done |
| Scheduling / provisioning / provider failures | Done |
| Idle node reaper | Done |
| Job lifecycle + cancel | Done |
| Fairness policy + alternative comparison | Done (FIFO vs team round-robin) |
| Team cost reporting | Done |
| Restart safety | Done |
| HTTP API + Swagger | Done |
| Failure retrieval + Precision@3/@5 | Done |
| Trace replay + analysis | Done |
| Interruptible nodes | **Not implemented** (optional) |

---

## Quick start (csh/tcsh-friendly)

```csh
cd keysight
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/ -q
```

Expected: **86 passed**.

### Run the HTTP service

```csh
source .venv/bin/activate
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- Swagger UI: http://127.0.0.1:8000/docs  
- Health: http://127.0.0.1:8000/health  
- Default DB file: `broker.db` (override with `setenv BROKER_DB_PATH /tmp/broker.db` in csh)

### Example API flow

```csh
# Submit
curl -s -X POST http://127.0.0.1:8000/api/v1/jobs \
  -H 'Content-Type: application/json' \
  -d '{"team":"vision","gpus":1,"estimated_duration_seconds":120,"priority":"high","idempotency_key":"demo-1"}'

# Advance simulated time (boot ~4-8 min)
curl -s -X POST http://127.0.0.1:8000/api/v1/simulation/advance \
  -H 'Content-Type: application/json' \
  -d '{"target_time":480}'

# Cost report
curl -s 'http://127.0.0.1:8000/api/v1/reports/cost?start=0'

# Retrieval
curl -s -X POST http://127.0.0.1:8000/api/v1/retrieval/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"rank aborted communicator error","top_k":5}'
```

**API jobs:** auto-complete using `estimated_duration_seconds` when time advances, unless you `cancel` or `complete` first.

---

## Tests

```csh
source .venv/bin/activate
python -m pytest tests/ -v
```

---

## Trace replay

```csh
source .venv/bin/activate
python scripts/replay_trace.py --compare
```

Outputs:

- `results/trace_replay.json` — measured metrics  
- `results/trace_replay_analysis.md` — short interpretation  

### Measured (seed=42, Priority FIFO)

| Metric | Value |
|---|---|
| Submitted / accepted / rejected | 494 / 492 / 2 |
| Terminal | 443 succeeded, 31 failed, 18 cancelled |
| Never started | 0 |
| Total infrastructure cost | **$2977.19** |
| Consumed GPU-hours | 2103.70 |
| GPU utilization | 0.768 |
| Idle cost | $134.22 |

Team round-robin: **$2987.78** cost, similar utilization; redistributes waits (does not add capacity).

---

## Retrieval evaluation

```csh
source .venv/bin/activate
python scripts/eval_retrieval.py --min-score 0.15
```

### Measured

| Metric | Value |
|---|---|
| Precision@3 | **0.907** |
| Precision@5 | **0.800** |
| No-match accuracy | **1.000** (6/6) |

Details: `results/retrieval_eval.json`.

Precision@k = (hits in top-k ∩ expected_ids) / **k**, averaged only over questions with non-empty `expected_ids`.

---

## Configuration

Centralized in `app/config.py` (`BrokerConfig`):

| Knob | Default | Meaning |
|---|---|---|
| Node catalog | gpu-s/m/l | GPUs + hourly prices |
| `max_live_nodes` | 10 | Live = BOOTING + READY |
| Startup delay | 4–8 min | Until READY |
| `startup_failure_probability` | 0.03 | Accepted launch never ready |
| `startup_failure_timeout_seconds` | 15 min | When FAILED is reported |
| `billing_minimum_seconds` | 600 | 10-minute minimum |
| `idle_timeout_seconds` | 300 | Idle reaper |
| `team_isolation_mode` | `lifetime_team` | Owner pinned at provision |
| `scheduling_policy` | `priority_fifo` | Name; inject policy object in code |
| `random_seed` | 42 | Provider determinism |
| `retrieval_min_score` | 0.15 | No-match threshold |
| `retrieval_top_k` | 5 | Default search depth |

---

## Project layout

```text
app/
  api/           FastAPI routers + schemas
  broker/        models, service, policies, scheduler, provider, billing
  simulation/    clock, events, engine, replay
  storage/       SQLite schema + repository
  retrieval/     preprocess, TF-IDF, engine, evaluation
data/            original exercise datasets (unchanged)
results/         measured eval + replay outputs
scripts/         replay_trace.py, eval_retrieval.py
tests/
```

---

## Known limitations

1. **Interruptible nodes** not modeled.  
2. Retrieval is **lexical TF-IDF** only (no embeddings).  
3. Single SQLite writer — fine for the exercise, not a multi-region store.  
4. High `rejected_max_nodes` counters during replay count **retry attempts** at the node ceiling, not process crashes.  
5. `idle_cost` is a diagnostic approximation.

---

## AI assistance disclosure

Architecture and design were primarily suggested by me. **Cursor** was used for enhancements, scaffolding, implementation details, data analysis, and tests. The system was kept simple for live interview explanation and modification **without** AI.

---

## Development time

Exercise cap: **3 hours**. This implementation was developed iteratively with AI assistance across multiple sessions beyond a single uninterrupted 3-hour block.
