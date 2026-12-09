"""Measure token NLL on a fixed probability sequence and publish one complete checkpoint."""
import json
import math
import os
from pathlib import Path
import subprocess
import time

from site_metrics import Training, write

env = os.environ
area = Path(env["RUNQ_ATTEMPT_DIR"])
probabilities = [0.8, 0.4, 0.5, 0.9]
start = 0
total = 0.
if env["RUNQ_RESUME_MANIFEST"]:
    manifest = Path(env["RUNQ_RESUME_MANIFEST"])
    checkpoint = json.loads(manifest.read_text())
    saved = json.loads((manifest.parent / checkpoint["ranks"][0]["sha256"]).read_text())
    start, total = saved["step"], saved["total"]
metrics = Training(len(probabilities))
for step in range(start+1, len(probabilities)+1):
    begin = time.monotonic()
    nll = -math.log(probabilities[step-1])
    total += nll
    metrics.record(step=step,end_token=step,tokens=1,nll=nll,batch=1,seconds=time.monotonic()-begin)
    if step==2:
        path=area/"score-checkpoint.json"
        write(path,dict(step=step,total=total))
        metrics.save(step)
        subprocess.run([env["RUNQ_CLI"],"checkpoint",str(path),"--step",str(step)],check=True)
metrics.save()
write(env["TIDE_SITE_RESULT"],dict(tokens=len(probabilities),nll=total/len(probabilities)))
