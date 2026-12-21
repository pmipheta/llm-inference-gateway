# Sustained mixed-workload benchmark

- Duration: 30.0 s, Poisson offered rate 1.6/s, seed 7
- Workloads: short(max24) 40% / medium(max64) 35% / long(max128) 25%; cold cache
- Offered: 56, answered: 45, rejected429: 11, other errors: 0

| Metric | Value |
| --- | ---: |
| offered | 56 |
| answered | 45 |
| rejected_queue_full | 11 |
| other_errors | 0 |
| offered_rate_per_s | 1.6 |
| achieved_offered_rate_per_s | 1.754 |
| answered_rate_per_s | 1.41 |
| rejection_rate | 0.1964 |
| total_output_tokens | 1923 |
| aggregate_output_tokens_per_s | 60.23 |
| ttft_p50_ms | 1036.6 |
| ttft_p95_ms | 1809.6 |
| ttft_p99_ms | 2442.4 |
| end_to_end_p50_ms | 2824.6 |
| end_to_end_p95_ms | 6941.7 |
| end_to_end_p99_ms | 7287.0 |
| decode_tokens_per_s_p50 | 18.53 |
| wall_s | 31.93 |

## By workload

| Workload | Answered | TTFT p50 ms | TTFT p95 ms | End-to-end p95 ms | Decode tok/s p50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| short | 18 | 689.8 | 2442.4 | 3595.4 | 19.33 |
| medium | 19 | 1105.9 | 1866.8 | 4299.3 | 18.53 |
| long | 8 | 1432.8 | 1749.5 | 7287.0 | 17.43 |

## Time buckets

| Bucket start s | Offered | Answered | Rejected429 |
| ---: | ---: | ---: | ---: |
| 0 | 29 | 26 | 3 |
| 15 | 27 | 19 | 8 |
