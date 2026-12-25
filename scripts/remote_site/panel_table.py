"""Terminal tables for the mount client. No locale or third-party dependencies."""

import shutil
import unicodedata


def width(value):
    return sum(
        2 if unicodedata.east_asian_width(c) in ("W", "F") else 1
        for c in value if not unicodedata.combining(c)
    )


def table(rows, *, right=()):
    """Align cells in terminal columns. Fold wide rows only between cells."""
    data = [[str(cell) for cell in row] for row in rows]
    if not data:
        return
    if any(len(row) != len(data[0]) for row in data):
        raise ValueError("面板列数不一致")
    sizes = [max(map(width, col)) for col in zip(*data)]
    limit = shutil.get_terminal_size((100, 24)).columns
    gap = "  " if sum(sizes) + 2 * (len(sizes) - 1) <= limit else " "
    # Break in the same place for every row, including the header.
    starts = set()
    used = 0
    for i, size in enumerate(sizes):
        if i and used + len(gap) + size > limit:
            starts.add(i)
            used = 2
        elif i:
            used += len(gap)
        used += size
    for row in data:
        line = ""
        for i, cell in enumerate(row):
            pad = " " * (sizes[i] - width(cell))
            value = pad + cell if i in right else cell + pad
            if i in starts:
                if line.strip():
                    print(line.rstrip())
                line = "  " + value
            else:
                line += (gap if i else "") + value
        if line.strip():
            print(line.rstrip())


def items(label, values):
    """Keep long lists of group names and decisions within the terminal."""
    limit = shutil.get_terminal_size((100, 24)).columns
    line = label
    for value in values:
        if width(line) + 1 + width(value) > limit:
            print(line)
            line = "  " + value
        else:
            line += " " + value
    print(line)


def capacity_cells(cap):
    return (
        "全站显存", f"OOM {cap['events']} 次", f"涉及 {cap['tasks']} 项",
        f"其中已接受 {cap['accepted']} 项", f"当前显存阻塞 {cap['exhausted']} 项",
    )


def hardware_rows(groups):
    for row in groups:
        counts = "/".join(map(str,row["groups"]))
        detail = f'试跑实例 {row["trial_hosts"]} 最大空组 {row["trial_max"]}'
        if "adaptive_hosts" in row:
            detail += f' 扩展试跑 {row["adaptive_hosts"]} 最大空组 {row["adaptive_max"]}'
        if row.get("compatible") or row.get("warming"):
            detail += f' 其中兼容 {row.get("compatible",0)} 另待心跳 {row.get("warming",0)}'
        yield (row["chip"], f'实例 {row["hosts"]}', f'空 {row["idle"]}/{row["cards"]}',
               f'组 {counts}', detail)
