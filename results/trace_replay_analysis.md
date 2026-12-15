# Trace Replay Analysis

Measured with `python scripts/replay_trace.py --compare` (seed=42).

## Data handling

- 494 CSV rows → **492 accepted**, **2 rejected** (`gpus=3`, `gpus=16`).
- Timestamps UTC-normalized and sorted; duplicates kept as separate jobs.
- Scheduler saw estimates only; completions used `actual_minutes` + `outcome`.

## Priority FIFO (baseline)

| Metric | Value |
|---|---|
| Terminal | 443 succeeded, 31 failed, 18 cancelled |
| Never started | 0 |
| Total infra cost | **$2977.19** |
| Consumed GPU-hours | 2103.70 |
| GPU utilization | 0.768 |
| Idle cost | $134.22 |
| Provider | 202 launches; 4 planned startup failures; capacity rejects 28 |

Wait-time pressure is highest on **vision** (largest submitter): p50 ≈ 1.4 h, p95 ≈ 3.7 h.  
Smaller teams (`forecast`, `nlp`, `speech`) usually start within ~5–15 minutes at p50.

## Team round-robin (alternative)

Similar total cost (**$2987.78**, +$10.60) and utilization (−0.003).  
Round-robin does **not** magically fix cluster saturation under a 10-node cap; it mainly reorders who gets scarce capacity. Vision waits got worse (p50 ↑); some smaller-team jobs improved at the median (e.g. platform p50 → 0).

## Trade-offs

1. **FIFO + priority** helps urgent jobs but lets a dominant team (vision) occupy the queue narrative via volume.  
2. **Round-robin** improves cross-team fairness of *starts*, not total capacity — cost stays similar when the workload and node cap dominate.  
3. Both policies can leave large GPU jobs waiting while smaller jobs pack residual capacity (no size-based anti-starvation).  
4. High `rejected_max_nodes` counts are retry attempts while at the live-node ceiling — expected under load, not crashes.

## Bottom line

For this synthetic week, **Priority FIFO is a reasonable default**: slightly cheaper, clearer urgency semantics, and full completion. Round-robin is a useful fairness lever when stakeholder pain is “small teams never start,” not “bill too high.”
