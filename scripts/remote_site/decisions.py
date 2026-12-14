"""Run an optional scientific decision module from one immutable application release."""

import json
from pathlib import Path
import subprocess
import sys


def hook(root, state, mode, stage=None, *, snapshot=None):
    program = (root / "current").resolve(strict=True)
    if not (program / "app/r4_decisions.py").is_file():
        return 0 if mode == "advance" else []
    # The import cache belongs to one application revision, including its transitive imports.
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(program / "decisions.py"), mode, str(root), str(state),
         *([stage] if stage is not None else [])], capture_output=True, text=True,
        input=json.dumps(snapshot, ensure_ascii=False, allow_nan=False) if snapshot is not None else None,
    )
    if result.returncode:
        reason = (result.stderr or result.stdout).strip().splitlines()
        raise ValueError("科研裁决失败 " + (reason[-1] if reason else str(result.returncode)))
    return json.loads(result.stdout)


class ScientificReader:
    """One read-only frontier can be computed while the coordinator services ranks."""

    def __init__(self):
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scientific-frontier")
        self.future = None
        self.frontier = None

    def poll(self, root, state, frontier):
        if self.future is None:
            self.frontier = frontier
            self.future = self.pool.submit(hook, root, state, "prepare")
            return 0, None
        if not self.future.done():
            return 0, None
        future, self.future = self.future, None
        proposal = future.result()
        if self.frontier[:2] != frontier[:2]:
            return 0, None
        added = 0
        if proposal:
            if proposal.get("synchronous"):
                added = hook(root, state, "advance")
            else:
                added = hook(root, state, "commit", snapshot=proposal)
        return added, self.frontier

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    import contextlib

    program = Path(__file__).resolve().parent
    sys.path[:0] = [str(program / "app"), str(program), str(program / "runq")]
    with contextlib.redirect_stdout(sys.stderr):
        import r4_decisions
        mode, root, state, *stage = sys.argv[1:]
        if mode == "advance":
            count = r4_decisions.advance(Path(root), Path(state), program)
            if type(count) is not int or count < 0:
                raise ValueError("advance 必须返回已提交的变更数")
        elif mode == "prepare":
            prepare = getattr(r4_decisions, "prepare_advance", None)
            count = prepare(Path(root), Path(state), program) if prepare else {"synchronous": True}
        elif mode == "commit":
            count = r4_decisions.commit_advance(Path(root), Path(state), program, json.load(sys.stdin))
        elif mode == "stages":
            count = list(getattr(r4_decisions, "STAGES", []))
        elif mode == "validate_return":
            validate = getattr(r4_decisions, "validate_return", None)
            if validate is not None:
                plan = json.loads((Path(root) / "base/inputs/research.json").read_bytes())
                validate(plan, json.load(sys.stdin))
            count = None
        else:
            count = r4_decisions.stage_pending(Path(state), stage[0] if stage else None)
            if not isinstance(count, list):
                raise ValueError("stage_pending 必须返回尚待裁决的事项列表")
    print(json.dumps(count, allow_nan=False))
