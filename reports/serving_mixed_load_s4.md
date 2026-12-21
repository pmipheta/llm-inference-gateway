# Sustained mixed-workload benchmark

- Duration: 60.0 s, Poisson offered rate 0.8/s, seed 42
- Workloads: short(max24) 40% / medium(max64) 35% / long(max128) 25%; cold cache
- Offered: 43, answered: 43, rejected429: 0, other errors: 0

| Metric | Value |
| --- | ---: |
| offered | 43 |
| answered | 43 |
| rejected_queue_full | 0 |
| other_errors | 0 |
| offered_rate_per_s | 0.8 |
| achieved_offered_rate_per_s | 0.738 |
| answered_rate_per_s | 0.738 |
| rejection_rate | 0.0 |
| total_output_tokens | 1613 |
| aggregate_output_tokens_per_s | 27.69 |
| ttft_p50_ms | 449.7 |
| ttft_p95_ms | 568.7 |
| ttft_p99_ms | 630.2 |
| end_to_end_p50_ms | 1903.0 |
| end_to_end_p95_ms | 5074.9 |
| end_to_end_p99_ms | 7235.4 |
| decode_tokens_per_s_p50 | 21.77 |
| wall_s | 58.25 |

## By workload

| Workload | Answered | TTFT p50 ms | TTFT p95 ms | End-to-end p95 ms | Decode tok/s p50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| short | 23 | 467.2 | 627.8 | 2115.7 | 20.05 |
| medium | 15 | 434.3 | 568.7 | 2899.0 | 22.55 |
| long | 5 | 430.4 | 478.1 | 7235.4 | 20.51 |

## Time buckets

| Bucket start s | Offered | Answered | Rejected429 |
| ---: | ---: | ---: | ---: |
| 0 | 12 | 12 | 0 |
| 15 | 10 | 10 | 0 |
| 30 | 14 | 14 | 0 |
| 45 | 7 | 7 | 0 |
