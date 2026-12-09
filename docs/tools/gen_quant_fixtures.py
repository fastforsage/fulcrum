#!/usr/bin/env python3
"""Генератор «золотых» фикстур для регрессионных тестов декванта.

Что делает: собирает по 8 случайных блоков каждого квантованного типа,
прогоняет их через эталонный деквант **ggml** (`dequantize_row_*` из llama.cpp)
и кладёт в `crates/fulcrum-kernels/tests/fixtures/` пары:

    <тип>.bin   — сырые байты блоков (как в GGUF)
    <тип>.f32   — эталонные значения, посчитанные ggml

Тест `tests/golden_dequant.rs` читает `.bin`, деквантует нашим кодом и
сравнивает с `.f32`. Фикстуры закоммичены — для обычного `cargo test`
llama.cpp не нужен; этот скрипт запускают только чтобы *пересоздать* эталон.

Требуется `deq`, собранный из ggml (см. шапку `docs/tools/deq.c` и
docs/TESTING.md §5):
    deq <blocks.bin> <type_id> <block_bytes> <n_vals> <out.f32>
"""
import os
import random
import struct
import subprocess
import sys

DEQ = os.environ.get("DEQ", "/tmp/deq")
OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "..",
    "crates",
    "fulcrum-kernels",
    "tests",
    "fixtures",
)

# (имя, type_id GGUF, байт на блок, значений в блоке, смещение d, смещение dmin,
#  формат d: "f16" или "f32")
TYPES = [
    ("q4_0", 2, 18, 32, 0, None, "f16"),
    ("q4_1", 3, 20, 32, 0, 2, "f16"),
    ("q5_0", 6, 22, 32, 0, None, "f16"),
    ("q5_1", 7, 24, 32, 0, 2, "f16"),
    ("q8_0", 8, 34, 32, 0, None, "f16"),
    ("q2_k", 10, 84, 256, 80, 82, "f16"),
    ("q3_k", 11, 110, 256, 108, None, "f16"),
    ("q4_k", 12, 144, 256, 0, 2, "f16"),
    ("q5_k", 13, 176, 256, 0, 2, "f16"),
    ("q6_k", 14, 210, 256, 208, None, "f16"),
    ("q8_k", 15, 292, 256, 0, None, "f32"),
    ("iq4_nl", 20, 18, 32, 0, None, "f16"),
    ("iq4_xs", 23, 136, 256, 0, None, "f16"),
]

BLOCKS = 8
QK = 256


def f16_bits(v: float) -> int:
    """Значение → биты f16 (только нормальные числа)."""
    s = struct.pack("<e", v)
    return struct.unpack("<H", s)[0]


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    rnd = random.Random(20241209)  # фиксированное зерно: фикстуры воспроизводимы

    for name, dtype, block_bytes, per, d_off, dmin_off, dfmt in TYPES:
        blocks = bytearray()
        for _ in range(BLOCKS):
            b = bytearray(rnd.getrandbits(8) for _ in range(block_bytes))
            if dfmt == "f16":
                pack_d = lambda v: struct.pack_into("<H", b, d_off, f16_bits(v))
            else:
                pack_d = lambda v: struct.pack_into("<f", b, d_off, v)
            pack_d(rnd.uniform(0.001, 0.05))
            if dmin_off is not None:
                struct.pack_into("<H", b, dmin_off, f16_bits(rnd.uniform(0.0005, 0.02)))
            blocks += b

        raw_path = os.path.join(OUT, f"{name}.bin")
        ref_path = os.path.join(OUT, f"{name}.f32")
        with open(raw_path, "wb") as f:
            f.write(blocks)

        subprocess.run(
            [DEQ, raw_path, str(dtype), str(block_bytes), str(per), ref_path],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        n = os.path.getsize(ref_path) // 4
        assert n == BLOCKS * per, f"{name}: {n} значений вместо {BLOCKS * per}"
        print(f"{name}: {len(blocks)} Б блоков → {n} значений эталона (per={per})")

    print("готово:", os.path.normpath(OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
