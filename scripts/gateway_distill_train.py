"""Gateway-specific 3B router LoRA experiment + held-out benchmark evaluation."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "artifacts" / "gateway_distill3b" / "adapter"
CACHE = Path(
    os.getenv("GATEWAY_DISTILL_CACHE", str(ROOT.parent / "askdata-local" / "artifacts" / "hf_cache_distill"))
)
MODEL = "Qwen/Qwen2.5-3B-Instruct"
LABELS = ["math", "grounded_qa", "knowledge", "classification", "code"]


def parse(text):
    try:
        from llm_gateway.agents.rag import _extract_json

        v = _extract_json(text)
        if v.get("family") in LABELS:
            return v["family"]
    except Exception:
        pass
    low = text.lower()
    for x in LABELS:
        if x in low:
            return x
    return None


class DS:
    def __init__(self, rows, tok):
        self.items = []
        for r in rows:
            msgs = [
                {
                    "role": "system",
                    "content": 'You classify AI gateway requests. Reply ONLY JSON like {"family":"math"}. Label is one of math, grounded_qa, knowledge, classification, code.',
                },
                {"role": "user", "content": r["prompt"]},
            ]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            target = json.dumps({"family": r["category"]}) + (tok.eos_token or "")
            p = tok(prompt, add_special_tokens=False, truncation=True, max_length=700)
            t = tok(target, add_special_tokens=False, max_length=20)
            ids = p["input_ids"] + t["input_ids"]
            self.items.append(
                {
                    "input_ids": ids,
                    "attention_mask": [1] * len(ids),
                    "labels": [-100] * len(p["input_ids"]) + t["input_ids"],
                }
            )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def main():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    traces = [
        json.loads(x)
        for x in (ROOT / "reports" / "gateway_router_teacher_traces.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if x.strip()
    ]
    train = [r for r in traces if r["verified"]]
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
    tok.pad_token = tok.eos_token if tok.pad_token is None else tok.pad_token
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        cache_dir=str(CACHE),
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        low_cpu_mem_usage=True,
        device_map={"": "cuda"},
    )
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    args = TrainingArguments(
        output_dir=str(ADAPTER),
        num_train_epochs=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=4,
        save_strategy="no",
        report_to="none",
        optim="adamw_torch",
        max_grad_norm=0.3,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        seed=42,
    )
    tr = Trainer(
        model=model,
        args=args,
        train_dataset=DS(train, tok),
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
    )
    result = tr.train()
    ADAPTER.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER))
    print("train rows", len(train), "loss", getattr(result, "training_loss", None), "saved", ADAPTER)


if __name__ == "__main__":
    main()
