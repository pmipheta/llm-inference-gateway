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
| achieved_offered_rate_per_s | 0.755 |
| answered_rate_per_s | 0.755 |
| rejection_rate | 0.0 |
| total_output_tokens | 1605 |
| aggregate_output_tokens_per_s | 28.18 |
| ttft_p50_ms | 476.5 |
| ttft_p95_ms | 1901.0 |
| ttft_p99_ms | 3459.6 |
| end_to_end_p50_ms | 1963.3 |
| end_to_end_p95_ms | 4669.0 |
| end_to_end_p99_ms | 5757.9 |
| decode_tokens_per_s_p50 | 23.97 |
| wall_s | 56.96 |

## By workload

| Workload | Answered | TTFT p50 ms | TTFT p95 ms | End-to-end p95 ms | Decode tok/s p50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| short | 23 | 487.3 | 1603.6 | 2599.8 | 23.51 |
| medium | 15 | 425.3 | 1971.8 | 3510.2 | 24.38 |
| long | 5 | 415.3 | 1901.0 | 5757.9 | 23.08 |

## Time buckets

| Bucket start s | Offered | Answered | Rejected429 |
| ---: | ---: | ---: | ---: |
| 0 | 12 | 12 | 0 |
| 15 | 10 | 10 | 0 |
| 30 | 14 | 14 | 0 |
| 45 | 7 | 7 | 0 |
