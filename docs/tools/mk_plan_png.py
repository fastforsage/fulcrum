#!/usr/bin/env python3
"""Генератор docs/plan.png — матрица «этапы × роли».

Только для документации: нужен Pillow (pip install pillow), в сборку движка
не входит и внешних зависимостей Rust-проекта не добавляет.

Запуск:  python3 docs/tools/mk_plan_png.py
"""
import os
from PIL import Image, ImageDraw, ImageFont

S = 2
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
fm = {s: ImageFont.truetype(F, int(s * S)) for s in (9, 10, 11, 12, 13)}
fb = {s: ImageFont.truetype(FB, int(s * S)) for s in (9, 10, 11, 12, 13, 16, 22)}

STAGES = [
    ("E0", "каркас,\nперенос", "готово", "#15803D"),
    ("E1", "GGUF +\nтокенизатор", "готово", "#15803D"),
    ("E2", "CPU-ядра,\nмини-GPT", "готово", "#15803D"),
    ("E3", "реальная\nмодель", "готово", "#15803D"),
    ("E4", "GPU/HIP\ngfx906", "следующий", "#B45309"),
    ("E5", "кванты, потоки,\nстриминг, MoE", "план", "#6B7280"),
]

ROLES = [
    ("R1", "Ядро и рантайм"),
    ("R2", "Форматы и кванты"),
    ("R3", "GPU / HIP"),
    ("R4", "Инфраструктура"),
    ("R5", "QA и сверка"),
    ("R6", "Документация"),
]

# (роль, этап) → (степень, текст)   степень: A=A/R, R=R, C=C, . = нет
CELLS = {
    ("R1", 0): ("C", "перенос\nрантайма"),
    ("R1", 1): ("I", ""),
    ("R1", 2): ("A", "ядра,\nмини-GPT,\nмонитор"),
    ("R1", 3): ("A", "форвард,\nKV, RoPE"),
    ("R1", 4): ("C", "trait\nBackend"),
    ("R1", 5): ("A", "потоки,\nSIMD,\nстриминг"),

    ("R2", 0): ("C", ""),
    ("R2", 1): ("A", "GGUF v3,\nSPM"),
    ("R2", 2): ("C", "moe_gate"),
    ("R2", 3): ("A", "деквант\n4 типов"),
    ("R2", 4): ("C", "деквант\nна GPU"),
    ("R2", 5): ("R", "Q6_K,\nQ8_0,\nIQ*"),

    ("R3", 0): (".", ""),
    ("R3", 1): (".", ""),
    ("R3", 2): (".", ""),
    ("R3", 3): ("I", ""),
    ("R3", 4): ("A", "dlopen HIP,\nядра,\nKV в VRAM"),
    ("R3", 5): ("C", "подсказки\nпо WMMA"),

    ("R4", 0): ("A", "install.sh,\nDocker, CI"),
    ("R4", 1): ("R", "CI-тесты"),
    ("R4", 2): ("R", ""),
    ("R4", 3): ("R", "образ\nобновлён"),
    ("R4", 4): ("R", "флаг\n--backend"),
    ("R4", 5): ("A", "релиз\nv1.0"),

    ("R5", 0): ("I", ""),
    ("R5", 1): ("R", "токены"),
    ("R5", 2): ("R", "тесты\nядер"),
    ("R5", 3): ("R", "сверка\nс llama.cpp"),
    ("R5", 4): ("R", "паритет\nCPU↔GPU"),
    ("R5", 5): ("R", "бенчмарк"),

    ("R6", 0): ("R", "README"),
    ("R6", 1): ("I", ""),
    ("R6", 2): ("I", ""),
    ("R6", 3): ("R", "кванты,\nметодика"),
    ("R6", 4): ("I", ""),
    ("R6", 5): ("R", "CHANGELOG"),
}

STYLE = {
    "A": ("#DCFCE7", "#15803D", "A/R"),
    "R": ("#DBEAFE", "#1D4ED8", "R"),
    "C": ("#F3F4F6", "#6B7280", "C"),
    "I": ("#FAFAFA", "#9CA3AF", "I"),
    ".": ("#FFFFFF", "#E5E7EB", ""),
}

CW, RH, RX = 180, 62, 208   # ширина колонки этапа, высота строки, ширина колонки роли
X0, Y0 = 40, 116
W = X0 + RX + CW * len(STAGES) + 40
H = Y0 + RH * len(ROLES) + 190

img = Image.new("RGB", (W * S, H * S), "#FFFFFF")
d = ImageDraw.Draw(img)


def t(x, y, s, size=11, bold=False, fill="#111827", font=None):
    d.multiline_text((x * S, y * S), s, font=font or ((fb if bold else fm)[size]),
                     fill=fill, spacing=int(2 * S))


t(40, 22, "Fulcrum — план по ролям (E0–E5)", 22, bold=True)
t(40, 56, "A/R — делает и принимает решение · R — делает · C — консультирует · I — надо держать в курсе", 12, fill="#4B5563")

# шапка этапов
for j, (code, sub, status, col) in enumerate(STAGES):
    x = X0 + RX + j * CW
    d.rounded_rectangle([x * S + 3 * S, Y0 * S, (x + CW - 6) * S, (Y0 + 44) * S],
                        radius=6 * S, fill="#F9FAFB", outline=col, width=2)
    t(x + 10, Y0 + 4, f"{code}", 13, bold=True, fill=col)
    t(x + 44, Y0 + 3, sub, 10, fill="#374151")
    tw = d.textlength(status, font=fm[9]) / S
    d.rectangle([(x + CW - 12 - tw - 5) * S, (Y0 + 30) * S, (x + CW - 9) * S, (Y0 + 42) * S], fill="#FFFFFF")
    t(x + CW - 12 - tw, Y0 + 30, status, 9, fill=col)

# строки ролей
for i, (rcode, rname) in enumerate(ROLES):
    y = Y0 + 44 + i * RH
    label = f"{rcode}  {rname}"
    t(X0, y + 18, label, 11, bold=True, fill="#111827")
    d.line([(X0 * S, (y + RH) * S), ((W - 40) * S, (y + RH) * S)], fill="#E5E7EB", width=1)
    for j in range(len(STAGES)):
        x = X0 + RX + j * CW
        deg, text = CELLS[(rcode, j)]
        fill, stroke, mark = STYLE[deg]
        if deg == ".":
            continue
        d.rounded_rectangle([x * S + 3 * S, y * S + 3 * S, (x + CW - 6) * S, (y + RH - 4) * S],
                            radius=6 * S, fill=fill, outline="#FFFFFF", width=1)
        d.rectangle([(x + 6) * S, (y + 6) * S, (x + 6 + 4) * S, (y + RH - 7) * S], fill=stroke)
        t(x + 14, y + 5, mark, 9, bold=True, fill=stroke)
        if text:
            t(x + 14, y + 18, text, 10, fill="#374151")

# легенда
ly = Y0 + 44 + len(ROLES) * RH + 18
t(X0, ly, "Ближайшая очередь:", 12, bold=True)
t(X0, ly + 22, "1. trait Backend + CpuBackend (R1) · 2. потоки в GEMV и замер (R1) · 3. Q6_K + Q8_0 (R2)", 11, fill="#374151")
t(X0, ly + 42, "4. fulcrum bench, фиксируем базовую линию (R5) · 5. прототип dlopen HIP (R3) · 6. «проверь сам» в README (R6)", 11, fill="#374151")
t(X0, ly + 70, "Оценки и критерии приёмки — docs/PLAN.md §4; техническое описание — docs/ARCHITECTURE.md", 10, fill="#6B7280")

out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plan.png")
img.save(out)
print("сохранено:", out, img.size)
