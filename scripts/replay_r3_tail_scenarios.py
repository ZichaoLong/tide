"""Replay the v5 cohort with the historical training rates of its two longest formal suffixes."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile


def read(path):
    return json.loads(path.read_text())


def apply_suffix(rows, name, batch, ranks, rate, eval_rate):
    suffixes = [r for r in rows if r["stage"] == "new_b" and r["model"] == name]
    chosen, = [r for r in suffixes if (r["batch"], r["ranks"]) == (batch, ranks)]
    for row in suffixes:
        row["scenario_selected"] = int(row is chosen)
    chosen["hours"] = (chosen["remaining_train_tokens"] / rate + chosen["eval_tokens"] / eval_rate) / 3600
    held, = [r for r in rows if r["stage"] == "confirmation" and r["model"] == name]
    for field in ("batch", "hbm_mib_per_rank", "ram_mib_per_rank"):
        held[field] = chosen[field]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing the unpacked v5 release and initial task table")
    parser.add_argument("--evidence", type=Path, default=Path(__file__).resolve().parents[1]
                        / "docs/evidence/r3-v5-tail-calibration-20261202.json")
    args = parser.parse_args()
    release = args.root / "releases/r3-efs-v5"
    sys.path[:0] = [str(release), str(release / "worker")]
    from r3_efs.policy import Policy
    from r3_efs.simulation import jobs_for, replay

    observations = read(args.evidence)["models"]
    d256, k8 = observations["d256"], observations["k8"]
    dual = (4, 2, min(s["rate"] for s in d256["old_screen_endpoints"] if s["world"] == 2))
    k8_single = (2, 1, min(s["reference_rate"] for s in k8["old_cloud_single_rank"]))
    k8_dual = (4, 2, min(s["rank0_train_tps"] for s in k8["old_local_dual_partial"]))
    cases = {
        "frozen": {},
        "D256_dual_K8_single": {d256["model"]: dual, k8["model"]: k8_single},
        "D256_dual_K8_dual": {d256["model"]: dual, k8["model"]: k8_dual},
    }
    initial = read(args.root / "tide-r3-efs-v5-tasks.json")
    published = read(args.root / "tide-r3-efs-v5-forecast.json")["scenarios"]["cpu+npu+sharing"]
    owners = read(release / "owners.json")
    results = {}
    with tempfile.TemporaryDirectory() as state:
        policy = Policy(release, state)
        for label, choices in cases.items():
            rows = deepcopy(initial)
            for name, (batch, ranks, rate) in choices.items():
                apply_suffix(rows, name, batch, ranks, rate, policy.rates[name]["eval_tps"])
            work = jobs_for(rows, owners, policy, with_cpu=True)
            runs = {str(n): replay(work, policy, n, sharing=True, speed=1) for n in (16, 32, 64)}
            if any(r["unfinished"] for r in runs.values()):
                raise ValueError(f"{label} left unfinished tasks")
            if not choices and any(r["days"] != published[n]["days"] for n, r in runs.items()):
                raise ValueError("baseline differs from the frozen forecast")
            results[label] = {"overrides": choices, "runs": runs}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
