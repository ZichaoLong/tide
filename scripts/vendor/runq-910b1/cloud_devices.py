"""Ascend device observations in the namespace granted to a ModelArts worker."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from .container import process_unit
from .host import boot_id, resident_identity

MIB = 2**20


def smi(*args):
    exe = shutil.which("npu-smi") or next((str(p) for p in
        (Path("/usr/local/sbin/npu-smi"), Path("/usr/local/Ascend/driver/tools/npu-smi")) if p.is_file()), "npu-smi")
    return subprocess.check_output([exe, "info", *args], text=True, errors="replace", timeout=7)


def mask(name):
    raw = os.environ.get(name)
    if raw is None or raw in ("all", "ALL"):
        return None
    if not raw.strip() or raw == "-1":
        return set()
    tokens = [item.strip() for item in raw.split(",")]
    if not all(token.isdigit() for token in tokens):
        raise ValueError("unsupported Ascend device mask: "+name)
    return set(map(int,tokens))


def mapping(text, *, device_nodes=None):
    assigned = mask("ASCEND_VISIBLE_DEVICES")
    runtime = mask("ASCEND_RT_VISIBLE_DEVICES")
    short_header = False
    header = ""
    rows = []
    for line in text.splitlines():
        fields = line.replace("|", " ").split()
        if fields and fields[0].casefold() == "npu":
            header = " ".join(fields)
        if " ".join(fields).casefold() == "npu id chip id chip logic id chip name":
            short_header = True
            continue
        if len(fields) < 4 or not all(v.isdigit() for v in fields[:3]):
            continue  # Headers and MCU rows have no numeric compute logic ID.
        board, chip, logic = map(int, fields[:3])
        if not short_header and fields[3].isdigit():
            physical = int(fields[3])
        elif short_header:
            model = "".join(fields[3:]).casefold()
            if model not in ("ascend910b1", "910b1") or chip != 0 or board != logic:
                raise ValueError(f"no explicit physical ID for NPU {board} chip {chip} logic {logic} ({' '.join(fields[3:])})")
            # This single-chip layout has no physical-ID column. Confirm the
            # identity mapping against the device files granted to the container.
            if device_nodes is None:
                device_nodes = {int(p.name[7:]) for p in Path("/dev").glob("davinci[0-9]*")
                                if p.name[7:].isdigit()}
            physical = board
            if physical not in device_nodes:
                continue
        else:
            continue
        if (assigned is None or physical in assigned) and (runtime is None or logic in runtime):
            rows.append((board, chip, logic, physical))
    if not rows:
        raise ValueError("npu-smi info -m returned no granted accelerator chips "
                         f"(header={header!r}, ASCEND_VISIBLE_DEVICES={assigned}, "
                         f"ASCEND_RT_VISIBLE_DEVICES={runtime})")
    if (len({(b, c) for b, c, _, _ in rows}) != len(rows)
            or len({logic for _, _, logic, _ in rows}) != len(rows)
            or len({physical for _, _, _, physical in rows}) != len(rows)):
        raise ValueError("ambiguous accelerator IDs in npu-smi info -m")
    return rows


def metric_layout(header):
    """Build the row pattern in driver column order, including optional host memory."""
    labels = re.findall(r"(?:(?:HBM|Memory)[\s_-]+Usage|[\w-]+)\s*\([^)]*\)", header, re.I)
    number = r"(?:\d+|N/A|NA|-)"
    pair = rf"{number}\s*/\s*{number}"
    columns = []
    for label in labels:
        name = re.sub(r"[\s_-]+", "-", label.split("(")[0].strip().casefold())
        if name == "aicore":
            columns.append(r"(?P<core>\d+|-|N/A|NA)")
        elif name == "hbm-usage" and re.search(r"\(Mi?B\)", label, re.I):
            columns.append(r"(?P<used>\d+)\s*/\s*(?P<total>\d+)")
        else:
            columns.append(rf"(?:{pair}|\S+)")
    return re.compile(r"\s+".join(columns), re.I)


def status_columns(line):
    if "|" in line:
        cols = [s.strip() for s in line.strip().strip("|").split("|")]
        if len(cols) >= 4 and cols[0].isdigit() and re.fullmatch(r"(?:Ascend\s*)?910B1", cols[1], re.I):
            return [" ".join(cols[:2]), *cols[2:]]
        return cols
    # Some CLI/log renderings preserve the two data lines but lose their vertical rules.
    board = re.fullmatch(r"\s*(\d+\s+(?:Ascend\s*)?910B1)\s+(\S+)\s+(.+?)\s*", line, re.I)
    if board:
        return board.groups()
    chip = re.fullmatch(r"\s*(\d+(?:\s+\d+)?)\s+([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.\d)\s+(.+?)\s*", line, re.I)
    return chip.groups() if chip else ()


def sample(table, rows, *, utilization=False):
    cards = {}
    for board, chip, logic, physical in rows:
        card = cards.setdefault(str(board), {"card":board,"scope":"allocation","chips":{},
                                                  "processes":[],"core":0,"used":0,"total":0,"health":"OK"})
        card["chips"][str(physical)] = {"board":board, "chip":chip, "logic":logic, "physical":physical}
    chips = {(rec["board"],rec["chip"]):rec for card in cards.values() for rec in card["chips"].values()}
    section = False
    processes_observed = False
    current = None
    health = None
    layout = None
    header = None
    for line in table.splitlines():
        cols = status_columns(line)
        if re.search(r'Process[\s-]+id',line,re.I):
            section = True
            processes_observed = bool(len(cols) >= 4 and cols[0].casefold().split() == ["npu", "chip"])
            continue
        metric_header = re.search(r"\baicore\s*\(%\)", line, re.I)
        if not section and metric_header:
            header = line[metric_header.start():].replace("|", " ")
            layout = metric_layout(header)
            continue
        if not cols:
            continue
        first = cols[0].split()
        if not section:
            metrics = " ".join(cols[2:])
            if len(first)>=2 and first[0].isdigit() and not first[1].isdigit() and len(cols)>=3:
                current = int(first[0])
                health = "OK" if cols[1].casefold() == "ok" else cols[1]
                if str(current) in cards:
                    cards[str(current)]["chip_model"] = " ".join(first[1:])
            elif len(first) in (1, 2) and all(x.isdigit() for x in first) and len(cols)>=3:
                rec = chips.get((current, int(first[0])))
                if rec and (len(first) == 1 or rec["physical"] == int(first[1])):
                    if layout is None:
                        # The single-chip row has a Memory pair followed by an HBM pair.
                        # Preserve the older two-ID row's trailing-HBM layout.
                        prefix = r"\d+\s*/\s*\d+\s+" if len(first) == 1 else r".*?"
                        match = re.fullmatch(r"(?P<core>\d+|-)\s+" + prefix
                                             + r"(?P<used>\d+)\s*/\s*(?P<total>\d+)", metrics)
                    else:
                        match = layout.fullmatch(metrics)
                    if match and {"used", "total", "core"} <= match.groupdict().keys():
                        rec.update(used=int(match["used"])*MIB, total=int(match["total"])*MIB,
                                   core=int(match["core"]) if match["core"].isdigit() else None,
                                   health=health, processes=[])
        elif len(first)==2 and all(x.isdigit() for x in first) and len(cols)>=4 and cols[1].isdigit():
            rec=chips.get(tuple(map(int,first)))
            if rec is not None and "processes" in rec:
                pid=int(cols[1])
                rec["processes"].append({"pid":pid, "identity":resident_identity(pid), "unit":process_unit(pid),
                                        "bytes":int(cols[3])*MIB if cols[3].isdigit() else None})
        elif first and first[0].isdigit():
            processes_observed = False
    for card in cards.values():
        card["process_table_observed"] = processes_observed
        for rec in card["chips"].values():
            if "total" not in rec or rec["total"]<=0 or rec["used"]>rec["total"]:
                raise ValueError(f"HBM unavailable on allocated chip {rec['physical']} (metrics={header!r})")
            card["used"] += rec["used"]
            card["total"] += rec["total"]
            card["core"]=max(card["core"],rec["core"] or 0)
            if rec["health"]!="OK":
                card["health"]=rec["health"]
            card["processes"].extend(rec["processes"])
            if utilization:
                usages=smi("-t","usages","-i",str(rec["board"]),"-c",str(rec["chip"]))
                values={k.strip():v.strip() for k,v in (line.split(":",1) for line in usages.splitlines() if ":" in line)}
                aicpu=values.get("Aicpu Usage Rate(%)","")
                rec["aicpu_percent_chip"]=int(aicpu) if aicpu.isdigit() else None
    return {"at":time.time(),"boot":boot_id(),"cards":cards}


def observe(utilization=False):
    rows=mapping(smi("-m"))
    return sample(smi(), rows, utilization=utilization)


def choose_chip(card, jobs, size):
    from .devices import accounting
    options=[]
    for phy, chip in card["chips"].items():
        on_chip=[job for job in jobs if (job.get("placement_chip") or {}).get("physical")==int(phy)]
        # Unknown attribution can only decrease the grant when comparing reservations.
        headroom=accounting(chip,on_chip)["available_bytes"]
        if chip["health"]=="OK" and headroom>=size:
            options.append((len(on_chip),-headroom,int(phy),chip))
    if options:
        best=min(options)[-1]
        return {k:best[k] for k in ("board","chip","logic","physical")}
    return None
