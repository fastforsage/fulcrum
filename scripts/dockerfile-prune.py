#!/usr/bin/env python3
"""Оставить в Dockerfile только стадии, нужные для запрошенной цели.

Зачем. Legacy-билдер (docker без buildx) исполняет стадии **по порядку до
целевой** и не умеет пропускать ненужные. В нашем Dockerfile `tiny` и `ext`
стоят раньше `gfx906`, поэтому `--target gfx906` тянул за собой сборку musl-
бинарника и runtime-слоя: лишние минуты и лишние шаги в логе, хотя образ
собирался один.

BuildKit сам отбрасывает ненужные стадии, поэтому этот скрипт нужен только
там, где его нет. `scripts/build-image.sh` вызывает его автоматически.

    ./scripts/dockerfile-prune.py Dockerfile gfx906 > /tmp/Dockerfile.gfx906

Ошибка (код 1), если цели нет в файле.
"""
import re
import sys

FROM_RE = re.compile(r"^\s*FROM\s+(?:--platform=\S+\s+)?(\S+)(?:\s+[aA][sS]\s+(\S+))?\s*$")
COPY_FROM_RE = re.compile(r"--from=(\S+)")


def parse(lines):
    """Разбить на преамбулу (ARG до первого FROM) и стадии."""
    preamble, stages = [], []
    cur = None
    for line in lines:
        m = FROM_RE.match(line)
        if m:
            base, name = m.group(1), m.group(2)
            cur = {"base": base, "name": name, "lines": [line], "index": len(stages)}
            stages.append(cur)
            continue
        if cur is None:
            preamble.append(line)
        else:
            cur["lines"].append(line)
    return preamble, stages


def refs(stage, stages):
    """На какие стадии ссылается эта: FROM <стадия> и COPY --from=..."""
    out = set()
    by_name = {s["name"]: s for s in stages if s["name"]}
    if stage["base"] in by_name and by_name[stage["base"]] is not stage:
        out.add(by_name[stage["base"]]["index"])
    for line in stage["lines"]:
        for ref in COPY_FROM_RE.findall(line):
            if ref in by_name and by_name[ref] is not stage:
                out.add(by_name[ref]["index"])
            elif ref.isdigit():
                i = int(ref)
                if 0 <= i < len(stages) and i != stage["index"]:
                    out.add(i)
    return out


def main(argv):
    if len(argv) != 3:
        print("usage: dockerfile-prune.py <Dockerfile> <цель>", file=sys.stderr)
        return 2
    path, target = argv[1], argv[2]
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()

    preamble, stages = parse(lines)
    by_name = {s["name"]: s for s in stages if s["name"]}
    if target.isdigit():
        idx = int(target)
        if not (0 <= idx < len(stages)):
            print(f"нет стадии с номером {target}", file=sys.stderr)
            return 1
    elif target in by_name:
        idx = by_name[target]["index"]
    else:
        print(f"нет цели «{target}» в {path}", file=sys.stderr)
        return 1

    # транзитивное замыкание зависимостей
    keep, stack = set(), [idx]
    while stack:
        i = stack.pop()
        if i in keep:
            continue
        keep.add(i)
        stack.extend(refs(stages[i], stages))

    out = list(preamble)
    for s in stages:
        if s["index"] in keep:
            out.extend(s["lines"])
    print("\n".join(out).rstrip() + "\n", end="")
    dropped = [s["name"] or str(s["index"]) for s in stages if s["index"] not in keep]
    if dropped:
        print(f"# пропущены стадии, не нужные для «{target}»: {', '.join(dropped)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
