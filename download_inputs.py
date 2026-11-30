"""Optional public-input download. Evaluation itself is offline.

Usage: python download_inputs.py --output inputs [--skip-model]
Downloads only the pinned public SciFact release and small MiniLM checkpoint.
"""
import argparse
import hashlib
import io
import json
import tarfile
import urllib.request
from pathlib import Path


def check(path, expected):
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f'Hash mismatch for {path.name}: {actual}')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--skip-model',action='store_true'); a=ap.parse_args()
    here=Path(__file__).parent; a.output.mkdir(parents=True,exist_ok=True)
    data=json.loads((here/'data_manifest.json').read_text())['files']
    archive=a.output/'data.tar.gz'
    if not archive.exists(): urllib.request.urlretrieve(data[0]['url'],archive)
    check(archive,data[0]['sha256'])
    with tarfile.open(archive,'r:gz') as tf:
        members=tf.getmembers()
        for item in data[1:]:
            name=Path(item['file']).name
            matches=[m for m in members if Path(m.name).name==name and m.isfile()]
            if len(matches)!=1: raise RuntimeError(f'Expected one archive member: {name}')
            path=a.output/'data'/name; path.parent.mkdir(exist_ok=True)
            path.write_bytes(tf.extractfile(matches[0]).read()); check(path,item['sha256'])
    if not a.skip_model:
        model=json.loads((here/'model_manifest.json').read_text())
        dest=a.output/'model'; dest.mkdir(exist_ok=True)
        for item in model['files']:
            path=dest/item['file']
            if not path.exists(): urllib.request.urlretrieve(item['url'],path)
            check(path,item['sha256'])
    print('Verified public inputs in',a.output)


if __name__=='__main__': main()
