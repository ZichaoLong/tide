"""Resolve and copy the installed maflow client into an immutable controller release."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile


def freeze(source, destination=None, expected=None):
    marker = source/'.maflow-tool.json'
    if marker.is_file():
        manifest = json.loads(marker.read_bytes())
        revision = manifest['commit']
        if (manifest.get('schema')!='maflow.tool.v1' or manifest.get('tool')!='maflow' or
                revision not in manifest.get('ancestors',[]) or 'maflow' not in manifest.get('files',{})):
            raise ValueError('invalid installed maflow manifest')
    else:
        revision = subprocess.check_output(['git','-C',source,'rev-parse','HEAD'],text=True).strip()
    if not re.fullmatch('[0-9a-f]{40}',revision) or expected and revision!=expected:
        raise ValueError('maflow revision changed during installation')
    if destination is not None:
        if marker.is_file():
            shutil.copytree(source,destination,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
            actual={}
            for path in destination.rglob('*'):
                if path.is_symlink():
                    raise ValueError('unexpected link in packaged maflow client')
                if path.is_file() and path!=destination/marker.name:
                    actual[path.relative_to(destination).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
            if json.loads((destination/marker.name).read_bytes())!=manifest or actual!=manifest['files']:
                raise ValueError('maflow files differ from the installed manifest')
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
