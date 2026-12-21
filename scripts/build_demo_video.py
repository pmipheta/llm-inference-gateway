"""Build the narrated 60-90 second Gateway demo video.

Requires Pillow, ffmpeg/ffprobe, and Windows SAPI voice for narration.
Outputs site/assets/demo.mp4 and demo-poster.png; intermediate files stay in artifacts/demo_video.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "charts"
SITE = ROOT / "site" / "assets"
WORK = ROOT / "artifacts" / "demo_video"
W, H = 1920, 1080
BG = "#fbfaff"
INK = "#171230"
MUTED = "#625b80"
BLUE = "#335cff"
ORANGE = "#ff7a33"
LIME = "#7bcc16"
PURPLE = "#8b5cf6"
FONT = "C:/Windows/Fonts/segoeui.ttf"
BOLD = "C:/Windows/Fonts/segoeuib.ttf"

NARRATION = [
    "This is LLM Inference Gateway: local fourteen B serving on an AMD Radeon. The goal: measure, find bottlenecks, and improve.",
    "Three layers: an OpenAI compatible Gateway for routing and streaming; llama c p p serving the model; and AskData Local as a client demo.",
    "At concurrency eight, unbounded waiting produced twelve second tail latency. Bounded admission control rejects excess requests with a fast four two nine, cutting time to first token sixty four percent.",
    "Four slots at twice the context keep six thousand tokens per slot, use about fourteen gigabytes, and raise peak throughput to sixty four tokens per second.",
    "Under sustained mixed overload, four slots answer more requests and raise output to sixty tokens per second. End to end tails rise: the report shows that tradeoff.",
    "Vulkan llama c p p reaches one hundred fifty eight tokens per second at concurrency eight, six times faster than native ROCm PyTorch. vLLM was unavailable on Windows and is documented as a blocker.",
    "Long prompts succeed up to fifty six hundred tokens. Prefill throughput stays near eight hundred tokens per second, while time to first token reaches seven seconds.",
    "One thousand two hundred fifty eight tests pass. Build, measure, improve, then measure again. Code and every chart are on GitHub.",
]


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def draw_wrapped(draw, text, xy, width, size, fill=INK, bold=False, gap=10):
    f = font(size, bold)
    lines = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        line = ""
        for word in words:
            trial = (line + " " + word).strip()
            if draw.textlength(trial, font=f) <= width:
                line = trial
            else:
                if line:
                    lines.append(line)
                line = word
        lines.append(line)
    y = xy[1]
    for line in lines:
        draw.text((xy[0], y), line, font=f, fill=fill)
        y += size + gap
    return y


def title_slide():
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 26, H), fill=BLUE)
    d.text((110, 120), "ML INFRASTRUCTURE PORTFOLIO", font=font(28, True), fill=PURPLE)
    d.text((110, 245), "LLM Inference Gateway", font=font(112, True), fill=INK)
    draw_wrapped(d, "Local 14B serving on a 16 GB AMD Radeon\nBenchmark → bottleneck → fix → re-measure", (112, 405), 1500, 48, MUTED)
    labels = [("Vulkan llama.cpp", ORANGE), ("ROCm PyTorch", BLUE), ("4 slots · 6144 ctx", LIME), ("1258 tests", PURPLE)]
    x = 112
    for label, color in labels:
        tw = d.textlength(label, font=font(30, True)) + 50
        d.rounded_rectangle((x, 680, x + tw, 748), radius=28, fill=color)
        d.text((x + 25, 696), label, font=font(30, True), fill="white" if color != LIME else INK)
        x += tw + 18
    d.text((112, 900), "github.com/pmipheta/llm-inference-gateway", font=font(36, True), fill=INK)
    d.text((112, 965), "A narrated benchmark walkthrough · 80 seconds", font=font(28), fill=MUTED)
    return im


def architecture_slide():
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((110, 90), "HOW THE STACK FITS TOGETHER", font=font(28, True), fill=PURPLE)
    d.text((110, 150), "One request, three layers", font=font(78, True), fill=INK)
    boxes = [
        (110, 310, 520, 260, BLUE, "CLIENTS", "Browser · API client\nAskData Local :8010\nOpenAI-compatible calls"),
        (700, 310, 520, 260, ORANGE, "GATEWAY :8000", "Routing · exact cache\nStreaming · admission\nRAG · citations · tools"),
        (1290, 310, 520, 260, LIME, "VULKAN llama.cpp", "Qwen2.5-14B Q5_K_M\nRadeon RX 9060 XT\n4 slots × 6144 ctx"),
    ]
    for x, y, w, h, color, title, body in boxes:
        d.rounded_rectangle((x, y, x + w, y + h), radius=30, fill=color)
        d.text((x + 34, y + 32), title, font=font(38, True), fill="white" if color != LIME else INK)
        draw_wrapped(d, body, (x + 34, y + 120), w - 60, 32, "white" if color != LIME else INK, gap=14)
    for x1, x2 in [(630, 700), (1220, 1290)]:
        d.line((x1, 440, x2, 440), fill=INK, width=8)
        d.polygon([(x2, 440), (x2 - 24, 420), (x2 - 24, 460)], fill=INK)
    d.rounded_rectangle((700, 690, 1240, 790), radius=24, fill="#fff2bf")
    d.text((735, 720), "Admission control: 4 active · 2 queued · fast 429", font=font(30, True), fill=INK)
    d.text((110, 880), "Instrumented with exact streaming token usage, TTFT, tail latency, queue rejections, register usage and tests.", font=font(32), fill=MUTED)
    d.text((110, 940), "Measured, not assumed. Every chart has raw JSON/Markdown in the repo.", font=font(32, True), fill=INK)
    return im


def chart_slide(filename, number):
    chart = Image.open(REPORTS / filename).convert("RGB")
    height = H
    width = int(chart.width * height / chart.height)
    chart = chart.resize((width, height), Image.Resampling.LANCZOS)
    im = Image.new("RGB", (W, H), BG)
    im.paste(chart, ((W - width) // 2, 0))
    d = ImageDraw.Draw(im)
    d.text((30, 18), f"0{number}", font=font(34, True), fill=BLUE if number % 2 else ORANGE)
    return im


def closing_slide():
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, 24), fill=LIME)
    d.text((110, 120), "BUILD → MEASURE → IMPROVE → MEASURE AGAIN", font=font(30, True), fill=PURPLE)
    d.text((110, 210), "Evidence over adjectives.", font=font(92, True), fill=INK)
    stats = [("157.5 tok/s", "Vulkan 3B c=8"), ("−64%", "p95 TTFT at c=8"), ("4 slots", "6144 ctx each"), ("5658", "prompt tokens validated")]
    x = 110
    for value, label in stats:
        d.rounded_rectangle((x, 400, x + 400, 620), radius=28, fill="#ffffff", outline=INK, width=3)
        d.text((x + 26, 430), value, font=font(54, True), fill=BLUE)
        draw_wrapped(d, label, (x + 26, 520), 340, 28, MUTED)
        x += 430
    d.text((110, 720), "github.com/pmipheta/llm-inference-gateway", font=font(42, True), fill=INK)
    d.text((110, 790), "Reports · charts · reproducible benchmark scripts · 1258 passing tests", font=font(30), fill=MUTED)
    d.text((110, 900), "Thank you for watching.", font=font(44, True), fill=ORANGE)
    return im


def synthesize(text, out_wav, text_file):
    text_file.write_text(text, encoding="utf-8")
    script = f"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice('Microsoft Zira Desktop')
$s.Rate = 1
$s.SetOutputToWaveFile('{out_wav}')
$s.Speak([IO.File]::ReadAllText('{text_file}', [Text.Encoding]::UTF8))
$s.Dispose()
"""
    subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script], check=True)


def wav_duration(path):
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    SITE.mkdir(parents=True, exist_ok=True)
    slides = [title_slide(), architecture_slide(), chart_slide("serving_benchmark_baseline_vs_admission.png", 3),
              chart_slide("slot_scaling.png", 4), chart_slide("mixed_load.png", 5), chart_slide("engine_bakeoff.png", 6),
              chart_slide("long_context.png", 7), closing_slide()]
    wavs = []
    for index, text in enumerate(NARRATION, start=1):
        wav = WORK / f"voice_{index:02d}.wav"
        synthesize(text, wav, WORK / f"voice_{index:02d}.txt")
        wavs.append(wav)
        slides[index - 1].save(WORK / f"slide_{index:02d}.png")
    raw = sum(wav_duration(w) for w in wavs)
    tempo = max(1.0, raw / 82.0)
    durations = []
    for i, w in enumerate(wavs, start=1):
        dur = wav_duration(w) / tempo + 0.8
        durations.append(dur)
        seg = WORK / f"segment_{i:02d}.mp4"
        cmd = ["ffmpeg", "-y", "-loop", "1", "-i", str(WORK / f"slide_{i:02d}.png"), "-i", str(w),
               "-filter_complex", f"[1:a]atempo={tempo:.4f},apad[a]", "-map", "0:v", "-map", "[a]", "-t", f"{dur:.3f}",
               "-r", "24", "-c:v", "libx264", "-preset", "veryfast", "-crf", "25", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "96k", str(seg)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    concat = WORK / "concat.txt"
    concat.write_text("".join(f"file '{WORK / f'{seg}'}'\n" for seg in [f"segment_{i:02d}.mp4" for i in range(1, len(slides) + 1)]), encoding="utf-8")
    out = SITE / "demo.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat), "-c", "copy", "-movflags", "+faststart", str(out)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    shutil.copyfile(WORK / "slide_01.png", SITE / "demo-poster.png")
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration,size", "-of", "json", str(out)], text=True)
    info = json.loads(probe)["format"]
    print(json.dumps({"raw_narration_s": round(raw, 1), "tempo": round(tempo, 3), "segments_s": [round(x, 1) for x in durations], "final_duration_s": round(float(info["duration"]), 1), "bytes": int(info["size"]), "video": str(out)}, indent=2))


if __name__ == "__main__":
    main()
