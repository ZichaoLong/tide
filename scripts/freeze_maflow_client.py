"""Resolve and copy the installed maflow client into an immutable controller release."""
import argparse
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile


def freeze(source, destination=None, expected=None):
    marker = source/'.maflow-tool.json'
    if marker.is_file():
        revision = json.loads(marker.read_bytes())['commit']
    else:
        revision = subprocess.check_output(['git','-C',source,'rev-parse','HEAD'],text=True).strip()
    if not re.fullmatch('[0-9a-f]{40}',revision) or expected and revision!=expected:
        raise ValueError('maflow revision changed during installation')
    if destination is not None:
        if marker.is_file():
            sys.path.insert(0,str(source))
            from ma_dist import verify_tree
            shutil.copytree(source,destination,ignore=shutil.ignore_patterns('__pycache__'))
            verify_tree(destination,'maflow',revision)
        else:
            payload=subprocess.check_output(['git','-C',source,'archive',revision])
            with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
                archive.extractall(destination,filter='data')
    return revision


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--copy',type=Path)
    parser.add_argument('--expected')
    args=parser.parse_args()
    print(freeze(args.source,args.copy,args.expected))
