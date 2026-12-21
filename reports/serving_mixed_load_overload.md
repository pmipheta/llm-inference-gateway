# Sustained mixed-workload benchmark

- Duration: 30.0 s, Poisson offered rate 1.6/s, seed 7
- Workloads: short(max24) 40% / medium(max64) 35% / long(max128) 25%; cold cache
- Offered: 56, answered: 33, rejected429: 23, other errors: 0

| Metric | Value |
| --- | ---: |
| offered | 56 |
| answered | 33 |
| rejected_queue_full | 23 |
| other_errors | 0 |
| offered_rate_per_s | 1.6 |
| achieved_offered_rate_per_s | 1.778 |
| answered_rate_per_s | 1.048 |
| rejection_rate | 0.4107 |
| total_output_tokens | 1287 |
| aggregate_output_tokens_per_s | 40.86 |
| ttft_p50_ms | 1477.1 |
| ttft_p95_ms | 3633.3 |
| ttft_p99_ms | 4398.4 |
| end_to_end_p50_ms | 2884.2 |
| end_to_end_p95_ms | 5689.2 |
| end_to_end_p99_ms | 5818.4 |
| decode_tokens_per_s_p50 | 23.85 |
| wall_s | 31.49 |

## By workload

| Workload | Answered | TTFT p50 ms | TTFT p95 ms | End-to-end p95 ms | Decode tok/s p50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| short | 17 | 1228.1 | 3633.3 | 4570.4 | 24.06 |
| medium | 11 | 1576.4 | 4398.4 | 5818.4 | 23.77 |
| long | 5 | 1430.2 | 1706.3 | 5689.2 | 23.85 |

## Time buckets

| Bucket start s | Offered | Answered | Rejected429 |
| ---: | ---: | ---: | ---: |
| 0 | 29 | 21 | 8 |
| 15 | 27 | 12 | 15 |
