from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(
    os.getenv("GATEWAY_DISTILL_CACHE", str(ROOT.parent / "askdata-local" / "artifacts" / "hf_cache_distill"))
)
ADAPTER = ROOT / "artifacts" / "gateway_distill3b" / "adapter"
MODEL = "Qwen/Qwen2.5-3B-Instruct"
LABELS = ["math", "grounded_qa", "knowledge", "classification", "code"]


def parse(text):
    low = text.lower()
    for x in LABELS:
        if x in low:
            return x
    return None


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bench = [
        json.loads(x)
        for x in (ROOT / "eval" / "datasets" / "real_bench_200.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if x.strip()
    ]
    by = {k: [] for k in LABELS}
    for item in bench:
        if len(by[item["category"]]) < 20:
            by[item["category"]].append(item)
    test = [x for k in LABELS for x in by[k]]
    tok = AutoTokenizer.from_pretrained(MODEL, cache_dir=str(CACHE))
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        cache_dir=str(CACHE),
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        low_cpu_mem_usage=True,
        device_map={"": "cuda"},
    )

    def evaluate(m, name):
        m.eval()
        ok = 0
        lats = []
        for item in test:
            msgs = [
                {
                    "role": "system",
                    "content": 'You classify AI gateway requests. Reply ONLY JSON like {"family":"math"}. Label is one of math, grounded_qa, knowledge, classification, code.',
                },
                {"role": "user", "content": item["messages"][0]["content"]},
            ]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=700).to("cuda")
            st = time.perf_counter()
            with torch.no_grad():
                ids = m.generate(
                    **inputs,
                    max_new_tokens=16,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            lats.append((time.perf_counter() - st) * 1000)
            out = tok.decode(ids[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)
            ok += parse(out) == item["category"]
        print(name, "accuracy", ok / len(test), "median_ms", statistics.median(lats), flush=True)
        return {
            "n": len(test),
            "correct": ok,
            "accuracy": round(ok / len(test), 4),
            "median_latency_ms": round(statistics.median(lats), 1),
        }

    base_res = evaluate(model, "base3b")
    lora = PeftModel.from_pretrained(model, str(ADAPTER))
    lora_res = evaluate(lora, "lora3b")
    report = {
        "model": MODEL,
        "train_rows": 86,
        "test_rows": len(test),
        "test_source": "real_bench_200 first20/category stratified (100 heldout)",
        "train_source": "real_dev_500 first20/category teacher verified",
        "base_3b": base_res,
        "lora_3b": lora_res,
        "delta_accuracy": round(lora_res["accuracy"] - base_res["accuracy"], 4),
        "serving_decision": "experiment only; no live Gateway routing changed this cycle",
    }
    (ROOT / "reports" / "gateway_distill_router_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
