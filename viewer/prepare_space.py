"""Prepare a new self-contained Docker Space directory, without publishing it."""
import argparse
from pathlib import Path
import shutil

p=argparse.ArgumentParser(description=__doc__);p.add_argument('destination');a=p.parse_args()
root=Path(__file__).resolve().parents[1];dest=Path(a.destination).resolve();dest.mkdir(parents=True,exist_ok=False)
for name in ('tfs','tern','ternary','viewer'):
    shutil.copytree(root/name,dest/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.DS_Store'))
shutil.copyfile(root/'viewer/Dockerfile',dest/'Dockerfile')
shutil.copyfile(root/'viewer/SPACE_README.md',dest/'README.md')
print(dest)
