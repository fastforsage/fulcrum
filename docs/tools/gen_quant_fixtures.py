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

Требуется собранный llama.cpp и утилита `deq` (см. docs/TESTING.md §5):
    deq <file> <offset> <type_id> <n_vals>   + переменная DEQ_ALL=<выход.f32>
"""
import os
import random
import struct
import subprocess
import sys

DEQ = os.environ.get("DEQ", "/tmp/dump/deq")
OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "..",
    "crates",
    "fulcrum-kernels",
    "tests",
    "fixtures",
)

# (имя, type_id GGUF, байт на блок, смещение d, смещение dmin)
TYPES = [
    ("q2_k", 10, 84, 80, 82),
    ("q4_k", 12, 144, 0, 2),
    ("q5_k", 13, 176, 0, 2),
    ("iq2_xxs", 16, 66, 0, None),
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

    for name, dtype, block_bytes, d_off, dmin_off in TYPES:
        blocks = bytearray()
        for _ in range(BLOCKS):
            b = bytearray(rnd.getrandbits(8) for _ in range(block_bytes))
            d = rnd.uniform(0.001, 0.05)
            struct.pack_into("<H", b, d_off, f16_bits(d))
            if dmin_off is not None:
                struct.pack_into("<H", b, dmin_off, f16_bits(rnd.uniform(0.0005, 0.02)))
            blocks += b

        raw_path = os.path.join(OUT, f"{name}.bin")
        ref_path = os.path.join(OUT, f"{name}.f32")
        with open(raw_path, "wb") as f:
            f.write(blocks)

        # deq пишет эталон текстом (%.8f построчно) — перепаковываем в f32
        txt_path = ref_path + ".txt"
        env = dict(os.environ, DEQ_ALL=txt_path)
        subprocess.run([DEQ, raw_path, "0", str(dtype), str(BLOCKS * QK)],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        with open(txt_path, "r", encoding="ascii") as f:
            vals = [float(line) for line in f if line.strip()]
        os.remove(txt_path)
        assert len(vals) == BLOCKS * QK, f"{name}: {len(vals)} значений вместо {BLOCKS * QK}"
        with open(ref_path, "wb") as f:
            f.write(struct.pack(f"<{len(vals)}f", *vals))
        print(f"{name}: {len(blocks)} Б блоков → {len(vals)} значений эталона")

    print("готово:", os.path.normpath(OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
