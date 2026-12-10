#!/usr/bin/env python3
"""Сделать крошечный BPE-словарь в GGUF и эталонные id от llama.cpp.

Зачем: у нас были только SPM-словари, а современные модели (Qwen2/3/3.5,
Llama-3, Gemma) — BPE. Проверять свой BPE «на глаз» нельзя, поэтому эталон
снимается с llama.cpp (`llama_tokenize`), а словарь — свой, маленький.

Как устроено:
  1. 256 байтовых символов (GPT-2 byte↔unicode) + мержи для нескольких слов +
     спец-токены `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`;
  2. пишем GGUF только с метаданными (без тензоров) — `vocab_only` загрузка;
  3. гоняем `tokref` (см. `docs/tools/tokref.c`) по корпусу и сохраняем id.

Использование:
    python3 docs/tools/make_bpe_fixture.py --tokref /tmp/tokref/tokref
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "..", "crates", "fulcrum-tokenizer", "tests", "data")

# GPT-2 bytes_to_unicode()
def bytes_to_unicode() -> list[str]:
    """Байт → символ, таблица GPT-2 (индекс — сам байт)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    table = [""] * 256
    for b, c in zip(bs, cs):
        table[b] = chr(c)
    assert all(table), "в таблице байтов дыра"
    return table


BYTE_CHARS = bytes_to_unicode()

# Мержи: строим слова из букв, чтобы в словаре были не только одиночные байты.
WORDS = [" the", "the", " и", "and", "Hello", "world", "hello", "код", "тест", "function", "return"]
MERGES: list[tuple[str, str]] = []


def add_merges(word: str) -> None:
    """Разложить слово в цепочку мержей слева направо: (a,b) → ab."""
    if len(word) < 2:
        return
    left = word[0]
    for ch in word[1:]:
        pair = (left, ch)
        if pair not in MERGES:
            MERGES.append(pair)
        left += ch


def build_vocab() -> tuple[list[str], list[tuple[str, str]]]:
    # слово в байтовом алфавите: каждый байт UTF-8 → свой символ
    for w in WORDS:
        add_merges("".join(BYTE_CHARS[b] for b in w.encode("utf-8")))
    tokens = list(BYTE_CHARS)
    for a, b in MERGES:
        tokens.append(a + b)
    tokens += ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    return tokens, MERGES


def gguf_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def gguf_value(v) -> bytes:
    """Только нужные типы: строка (8), u32 (4), массив (9), bool (7)."""
    if isinstance(v, str):
        return struct.pack("<I", 8) + gguf_string(v)
    if isinstance(v, bool):
        return struct.pack("<I", 7) + struct.pack("<?", v)
    if isinstance(v, int):
        return struct.pack("<I", 4) + struct.pack("<I", v)
    if isinstance(v, list):
        if v and isinstance(v[0], int):
            # массив i32 (token_type)
            body = struct.pack("<Q", len(v)) + b"".join(struct.pack("<i", x) for x in v)
            return struct.pack("<I", 9) + struct.pack("<I", 5) + body
        body = struct.pack("<Q", len(v)) + b"".join(gguf_string(x) for x in v)
        return struct.pack("<I", 9) + struct.pack("<I", 8) + body
    raise TypeError(type(v))


def write_gguf(path: str, meta: list[tuple[str, object]]) -> None:
    out = bytearray(b"GGUF")
    out += struct.pack("<I", 3)  # версия
    out += struct.pack("<Q", 0)  # тензоров нет: грузим только словарь
    out += struct.pack("<Q", len(meta))
    for k, v in meta:
        out += gguf_string(k)
        out += gguf_value(v)
    with open(path, "wb") as f:
        f.write(out)


# Корпус: то, на чём BPE обычно и расходится — пробелы, пунктуация, цифры,
# кириллица, CJK, эмодзи, переводы строк, сокращения.
CORPUS = [
    "Hello world",
    " Hello",
    "hello world!",
    "the quick brown fox",
    "The code",
    "код тест",
    "привет мир",
    "func return",
    "12345",
    "1 2 3",
    "3.14",
    "a+b=c",
    "!!!",
    "'s 't 're 've 'm 'll 'd",
    "it's fine",
    "line1\\nline2",
    "line1\\n\\nline3",
    "  spaced  out  ",
    "x\\ty",
    "Привет, мир!",
    "日本語のテキスト",
    "emoji 😀 test",
    "mixed_under-score.dot",
    "text with  double  spaces",
    "\\n",
    " ",
    "The",
    "CODE",
    "qwerty",
]

SPECIAL = {"<|im_start|>": 0, "<|im_end|>": 1, "<|endoftext|>": 2}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokref", required=True, help="собранный tokref из llama.cpp")
    ap.add_argument("--pre", default="qwen2", help="tokenizer.ggml.pre (qwen2|qwen35|llama3|gpt2)")
    ap.add_argument("--name", default=None, help="имя фикстуры без .gguf")
    args = ap.parse_args()

    name = args.name or f"bpe-{args.pre}"
    os.makedirs(OUT_DIR, exist_ok=True)
    tokens, merges = build_vocab()
    n_base = len(tokens) - len(SPECIAL)
    merge_strs = [f"{a} {b}" for a, b in merges]
    meta = [
        ("general.architecture", "llama"),
        ("general.name", name),
        ("tokenizer.ggml.model", "gpt2"),
        ("tokenizer.ggml.tokens", tokens),
        ("tokenizer.ggml.merges", merge_strs),
        ("tokenizer.ggml.token_type", [1] * 256 + [1] * (n_base - 256) + [3] * len(SPECIAL)),
        ("tokenizer.ggml.bos_token_id", n_base + 0),
        ("tokenizer.ggml.eos_token_id", n_base + 2),
        ("tokenizer.ggml.unknown_token_id", 0),
        ("tokenizer.ggml.add_bos_token", False),
        ("tokenizer.ggml.add_eos_token", False),
    ]
    # `pre = none` — это и есть «старый добрый GPT-2»: ключа быть не должно
    pre = args.pre.strip().lower()
    if pre not in ("", "none", "gpt2-default"):
        meta.insert(3, ("tokenizer.ggml.pre", args.pre))
    gguf_path = os.path.join(OUT_DIR, f"{name}.gguf")
    write_gguf(gguf_path, meta)
    print(f"{name}: словарь {len(tokens)} токенов, мержей {len(merges)} → {gguf_path}")

    # эталон: llama.cpp считает id на том же файле
    inp = "\n".join(CORPUS) + "\n"
    out = subprocess.run(
        [args.tokref, gguf_path], input=inp.encode(), capture_output=True, check=False
    )
    if out.returncode != 0:
        print("tokref упал:", out.stderr.decode()[:500], file=sys.stderr)
        return 1
    lines = out.stdout.decode().strip("\n").split("\n")
    if len(lines) != len(CORPUS):
        print(f"строк {len(lines)}, а ждали {len(CORPUS)}", file=sys.stderr)
        return 1
    if any(l == "ERR" for l in lines):
        print("tokref вернул ERR — словарь не принят", file=sys.stderr)
        return 1
    exp_path = os.path.join(OUT_DIR, f"{name}.ids")
    with open(exp_path, "w", encoding="utf-8") as f:
        f.write("# текст\tid через пробел — эталон llama.cpp (llama_tokenize)\n")
        for text, ids in zip(CORPUS, lines):
            f.write(f"{text}\t{ids}\n")
    print(f"эталон → {exp_path} ({len(lines)} строк)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
