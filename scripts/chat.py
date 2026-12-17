r"""Simple terminal chat client for the running LLM gateway.

Examples:
  .\.venv\Scripts\python.exe scripts\chat.py
  .\.venv\Scripts\python.exe scripts\chat.py "Explain caching in two sentences"
  .\.venv\Scripts\python.exe scripts\chat.py --model strong "What is 17 + 25?"
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import httpx

GATEWAY = "http://127.0.0.1:8000"


def answer(client: httpx.Client, prompt: str, model: str, max_tokens: int) -> bool:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
    }
    started = time.perf_counter()
    meta = None
    try:
        with client.stream("POST", GATEWAY + "/v1/chat/completions", json=payload) as response:
            if response.status_code != 200:
                response.read()
                print("Gateway error " + str(response.status_code) + ": " + response.text[:500])
                return False
            served = response.headers.get("x-gateway-model", model)
            print("\nAI (" + served + "): ", end="", flush=True)
            wrote_anything = False
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if chunk.get("error"):
                    print("\n[stream error] " + str(chunk["error"].get("message", chunk["error"])))
                    return False
                choices = chunk.get("choices") or []
                if choices:
                    text = (choices[0].get("delta") or {}).get("content")
                    if text:
                        wrote_anything = True
                        sys.stdout.write(text)
                        sys.stdout.flush()
                if chunk.get("gateway"):
                    meta = chunk["gateway"]
            if not wrote_anything:
                print("(empty response)", end="")
            print()
            if meta:
                elapsed = (time.perf_counter() - started) * 1000
                print(
                    "[" + str(meta.get("actual_model")) + " | tier=" + str(meta.get("tier"))
                    + " | route=" + str(meta.get("route_reason"))
                    + " | cache=" + str(meta.get("cache"))
                    + " | time=" + f"{elapsed:.0f} ms" + "]"
                )
            return True
    except httpx.ConnectError:
        print("\nCannot connect to the gateway at http://127.0.0.1:8000")
        print("Start the GPU product first, for example:")
        print(r"  powershell -ExecutionPolicy Bypass -File scripts\start_rocm_product.ps1")
        return False
    except httpx.TimeoutException:
        print("\nThe model took too long to answer. Check the engine terminal/logs.")
        return False


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Chat with the local LLM gateway.")
    parser.add_argument("question", nargs="*", help="Optional single question. Omit for interactive mode.")
    parser.add_argument("--model", default="auto", help="auto (default), small, medium, strong, or route:rules")
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()
    question = " ".join(args.question).strip()
    with httpx.Client(timeout=httpx.Timeout(300.0, connect=5.0)) as client:
        try:
            health = client.get(GATEWAY + "/health")
            health.raise_for_status()
        except Exception:
            print("Gateway is not running. Start it with scripts\\start_rocm_product.ps1 or scripts\\start_vulkan_product.ps1")
            return 1
        if question:
            return 0 if answer(client, question, args.model, args.max_tokens) else 1
        print("Local LLM Gateway chat")
        print("Type your question and press Enter. Type exit or quit to stop.")
        print("Model selection: auto uses always-strong for maximum quality after realistic evaluation. Use --model route:rules for the cheaper keyword policy, or --model route:learned_v2 / route:learned_v4 for learned routers.")
        while True:
            try:
                prompt = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break
            if not prompt:
                continue
            if prompt.lower() in {"exit", "quit", "q"}:
                print("Goodbye.")
                break
            answer(client, prompt, args.model, args.max_tokens)


if __name__ == "__main__":
    raise SystemExit(main())
