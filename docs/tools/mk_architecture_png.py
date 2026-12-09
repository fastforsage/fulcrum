#!/usr/bin/env python3
"""Генератор docs/architecture.png.

Только для документации: нужен Pillow (pip install pillow), в сборку движка
не входит и внешних зависимостей Rust-проекта не добавляет.

Запуск:  python3 docs/tools/mk_architecture_png.py
"""
import os
from PIL import Image, ImageDraw, ImageFont

S = 2  # суперсэмплинг
W, H = 1200, 900

F = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
fm = {s: ImageFont.truetype(F, int(s * S)) for s in (10.5, 11, 11.5, 12, 13, 14)}
fb = {s: ImageFont.truetype(FB, int(s * S)) for s in (12, 13, 14, 16, 24)}

img = Image.new("RGB", (W * S, H * S), "#FFFFFF")
d = ImageDraw.Draw(img)


def t(x, y, s, size=13, bold=False, fill="#111827"):
    d.text((x * S, y * S), s, font=(fb if bold else fm)[size], fill=fill)


WARN = []


def box(x, y, w, h, title, lines, fill, stroke, dashed=False):
    for s_, f_, lim in [(title, 14, w - 24)] + [(ln, 11.5, w - 24) for ln in lines]:
        wpx = d.textlength(s_, font=(fb[14] if s_ is title else fm[11.5])) / S
        if wpx > lim:
            WARN.append(f"не влезает ({wpx:.0f} > {lim}): {s_}")
    if 32 + len(lines) * 17 + 8 > h:
        WARN.append(f"высоковато ({32 + len(lines) * 17} > {h}): {title}")
    if dashed:
        # пунктирная рамка
        step = 6
        for i in range(int(x * S), int((x + w) * S), step * 2):
            d.line([(i, y * S), (min(i + step, (x + w) * S), y * S)], fill=stroke, width=2)
            d.line([(i, (y + h) * S), (min(i + step, (x + w) * S), (y + h) * S)], fill=stroke, width=2)
        for j in range(int(y * S), int((y + h) * S), step * 2):
            d.line([(x * S, j), (x * S, min(j + step, (y + h) * S))], fill=stroke, width=2)
            d.line([((x + w) * S, j), ((x + w) * S, min(j + step, (y + h) * S))], fill=stroke, width=2)
        d.rectangle([x * S, y * S, (x + w) * S, (y + h) * S], fill=fill)
        for i in range(int(x * S), int((x + w) * S), step * 2):
            d.line([(i, y * S), (min(i + step, (x + w) * S), y * S)], fill=stroke, width=2)
            d.line([(i, (y + h) * S), (min(i + step, (x + w) * S), (y + h) * S)], fill=stroke, width=2)
        for j in range(int(y * S), int((y + h) * S), step * 2):
            d.line([(x * S, j), (x * S, min(j + step, (y + h) * S))], fill=stroke, width=2)
            d.line([((x + w) * S, j), ((x + w) * S, min(j + step, (y + h) * S))], fill=stroke, width=2)
    else:
        d.rounded_rectangle([x * S, y * S, (x + w) * S, (y + h) * S], radius=8 * S,
                            fill=fill, outline=stroke, width=2)
    t(x + 14, y + 10, title, 14, bold=True, fill=stroke)
    for i, ln in enumerate(lines):
        t(x + 14, y + 32 + i * 17, ln, 11.5, fill="#374151")


def arrow(x1, y1, x2, y2, label=None, color="#6B7280", dash=False):
    d.line([(x1 * S, y1 * S), (x2 * S, y2 * S)], fill=color, width=2)
    # наконечник
    import math
    ang = math.atan2((y2 - y1) * S, (x2 - x1) * S)
    L = 10 * S
    for s in (+0.42, -0.42):
        d.line([(x2 * S, y2 * S),
                ((x2 * S) - L * math.cos(ang - s), (y2 * S) - L * math.sin(ang - s))], fill=color, width=2)
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        tw = d.textlength(label, font=fm[11])
        d.rectangle([(mx * S) - tw / 2 - 3 * S, (my * S) - 8 * S, (mx * S) + tw / 2 + 3 * S, (my * S) + 8 * S],
                    fill="#FFFFFF")
        t(mx - tw / (2 * S), my - 7, label, 11, fill="#6B7280")


# ── заголовок ────────────────────────────────────────────────────────────────
t(40, 22, "Fulcrum — архитектура (E0–E3-г)", 24, bold=True, fill="#111827")
t(40, 58, "CPU-эталон полностью рабочий; пунктиром — точки расширения под E4 (GPU/HIP)", 12, fill="#4B5563")

# ── панель 1: крейты ─────────────────────────────────────────────────────────
d.rounded_rectangle([40 * S, 88 * S, 1160 * S, 606 * S], radius=10 * S, outline="#D1D5DB", width=2)
t(56, 98, "1. Крейты и зависимости (стрелка — «зависит от»)", 13, bold=True, fill="#6B7280")

box(420, 120, 360, 60, "fulcrum-cli — бинарь fulcrum",
    ["inspect · tokenize · generate · logits · tensor · serve"], "#EEF2FF", "#4F46E5")

box(236, 206, 384, 96, "fulcrum-runtime",
    ["llama.rs — форвард реальных весов из GGUF",
     "KV-cache, GQA, RoPE, сэмплинг",
     "lib.rs — мини-GPT на синтетике (эталон E2)"], "#E9F9EF", "#15803D")

box(650, 206, 370, 96, "fulcrum-server",
    ["веб-монитор: /sys/class/drm, /proc",
     "/  ·  /api/stats  ·  /health",
     "TCP/HTTP на 0.0.0.0:8090"], "#FFF7E6", "#B45309")

box(190, 330, 400, 96, "fulcrum-kernels",
    ["quant.rs — деквант k-квантов: Q2_K · Q4_K · Q5_K · IQ2_XXS",
     "плюс F16 / BF16 и таблицы IQ2",
     "lib.rs — matmul, softmax, rms_norm, attention"], "#EEF2FF", "#4F46E5")

box(620, 330, 300, 96, "fulcrum-tokenizer",
    ["SPM (SentencePiece), словарь из GGUF",
     "«▁» и dummy-prefix",
     "encode / decode"], "#F3E8FF", "#7C3AED")

box(950, 322, 200, 112, "E4: GPU/HIP (план)",
    ["trait Backend →",
     "HipBackend: dlopen",
     "(libamdhip64.so)",
     "ядра gfx906"], "#FAF5FF", "#9333EA", dashed=True)

box(300, 452, 620, 62, "fulcrum-gguf",
    ["шапка GGUF v3 · метаданные (Value) · таблица тензоров · DType и row_bytes"], "#E0F2FE", "#0369A1")

box(452, 532, 320, 60, "*.gguf",
    ["322 МБ — TinyLlama 1.1B, IQ2_XXS (2.06 bpw)"], "#F9FAFB", "#374151")

arrow(500, 180, 420, 206, "generate")
arrow(700, 180, 810, 206, "serve")
arrow(370, 302, 370, 330, "gemv")
arrow(560, 302, 700, 330, "encode")
arrow(330, 426, 400, 452, "строки тензоров")
arrow(760, 426, 760, 452)
arrow(600, 514, 600, 532, "байты")

# ── панель 2: путь токена ────────────────────────────────────────────────────
d.rounded_rectangle([40 * S, 626 * S, 1160 * S, 878 * S], radius=10 * S, outline="#D1D5DB", width=2)
t(56, 636, "2. Путь одного токена (generate)", 13, bold=True, fill="#6B7280")

bx, by, bw, bh, gap = 80, 690, 160, 70, 24
steps = [
    ("промпт", ["«Once upon a time»"], "#F9FAFB", "#374151"),
    ("SPM", ["1 9038 2501 263 931"], "#F3E8FF", "#7C3AED"),
    ("embed + 22 слоя", ["rms → q/k/v → RoPE", "attn (GQA) + SwiGLU"], "#EEF2FF", "#4F46E5"),
    ("rms_norm → lm_head", ["q5_K → 32 000 логитов"], "#E0F2FE", "#0369A1"),
    ("сэмплер", ["greedy | temp + top-k"], "#FFF7E6", "#B45309"),
    ("токен", ["→ stdout, снова в цикл"], "#E9F9EF", "#15803D"),
]
for i, (title, lines, fill, stroke) in enumerate(steps):
    x = bx + i * (bw + gap)
    d.rounded_rectangle([x * S, by * S, (x + bw) * S, (by + bh) * S], radius=8 * S,
                        fill=fill, outline=stroke, width=2)
    t(x + 10, by + 8, title, 12, bold=True, fill=stroke)
    for j, ln in enumerate(lines):
        t(x + 10, by + 30 + j * 16, ln, 11, fill="#374151")
    if i < len(steps) - 1:
        arrow(x + bw + 3, by + bh / 2, x + bw + gap - 3, by + bh / 2)

t(56, 782, "Веса не деквантятся заранее: GEMV берёт строку K-кванта, разворачивает её в буфер и сразу считает dot(f32).", 12, fill="#4B5563")
t(56, 802, "Память ≈ размер файла + KV-cache (22 · 2048 · 4 · 64 · 4 Б · 2 ≈ 46 МБ).", 12, fill="#4B5563")
t(56, 828, "Проверка: деквант ↔ ggml (побайтово) · логиты ↔ llama.cpp (на f32-модели ≤ 1e-4) · 38 тестов cargo test.", 12, fill="#4B5563")

for w_ in WARN:
    print("ПРЕДУПРЕЖДЕНИЕ:", w_)
img.save(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "architecture.png"))
print("сохранено: docs/architecture.png", img.size)
