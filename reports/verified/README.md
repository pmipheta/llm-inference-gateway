# Verified Math and Code Results

- Verified math: 33/40 = 82.5% on the frozen realistic benchmark math subset (GSM8K). Strong baseline14/40=35%. Verified rate38/40=95%. Average latency7.98s, avg prompt229.4 tokens, completion60.8.
- Verified code tracing: 20/20=100% on synthetic test code category vs strong10/20=50%. No model calls: exact code is run with restricted interpreter.
- One previously failed GSM8K case real-gsm-001: strong answered5; verified solver computed4 via code and returned4.

Raw: reports/verified/math_real_bench40.jsonl, math_real_bench40.json, code_trace_test20.jsonl, code_trace_test20.json. Details docs/RAG_AND_VERIFIED_TOOLS.md.
