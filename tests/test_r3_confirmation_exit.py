import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.mark.parametrize("independent", [True, False])
def test_rank_process_exit_after_publishing_confirmation(tmp_path, independent):
    # Use the deployed rank entry's sys.exit(main()) boundary, stubbing only evaluation.
    shutil.copyfile(SCRIPTS / "r3_window_device_entry.py", tmp_path / "job.py")
    shutil.copyfile(SCRIPTS / "tide_efs.py", tmp_path / "controller.py")
    receipt = {"protocol": "tide-r3-independent-sites/v1"} if independent else {}
    (tmp_path / "session.json").write_text(json.dumps(dict(base=str(SCRIPTS), receipt=receipt)))
    (tmp_path / "sitecustomize.py").write_text("""
import os, sys
from pathlib import Path
from types import SimpleNamespace
def evaluate(*args, **kwargs):
    if os.getenv("FAIL_EVALUATION"):
        raise ValueError("evaluation failed")
    Path("observation").write_text("completed")
    return {"confirmation": {"status": "completed"}}
sys.modules["r3_efs.offline"] = SimpleNamespace(site_confirmation=evaluate)
sys.modules["tide_calibration_products"] = SimpleNamespace(run_confirmation=evaluate)
""")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (tmp_path, SCRIPTS)))}
    cmd = [sys.executable, "-B", str(tmp_path / "job.py"), "_held", "area", "seal", "model", "key"]
    success = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert success.returncode == 0, success.stderr
    observation = tmp_path / "observation"
    assert observation.read_text() == "completed"
    observation.unlink()
    failed = subprocess.run(cmd, cwd=tmp_path, env={**env, "FAIL_EVALUATION": "1"}, capture_output=True, text=True)
    assert failed.returncode != 0 and "evaluation failed" in failed.stderr and not observation.exists()
