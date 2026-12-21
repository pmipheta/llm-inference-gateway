# Long-context validation

- Sequential cold-cache streaming requests, max_tokens=32, exact backend usage.
- Production profile: 4 slots, total context 24576, 6144 max context per slot.

| Target words | Actual prompt tokens | TTFT mean | TTFT max | End-to-end mean | Prompt tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 578 | 883.4 ms | 895.7 ms | 2339.3 ms | 654.4 | 21.3 |
| 2048 | 2109.5 | 2524.8 ms | 2630.2 ms | 3722.9 ms | 837.0 | 15.79 |
| 4096 | 4158.5 | 4984.3 ms | 5026.8 ms | 5539.3 ms | 834.4 | 11.71 |
| 5600 | 5658 | 7189.5 ms | 7312.0 ms | 8010.0 ms | 787.2 | 9.75 |
