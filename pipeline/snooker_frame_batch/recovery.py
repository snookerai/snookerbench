"""Preserve incomplete publications before retrying; never remove valid receipts."""
import re,uuid
from pathlib import Path

def quarantine_unreceipted(output):
    output=Path(output);clips=output/'clips'
    if not clips.is_dir():return []
    groups={}
    for p in clips.iterdir():
        match=re.match(r'^(frame-\d+)\.',p.name)
        if match and p.is_file():groups.setdefault(match[1],[]).append(p)
    moved=[]
    for sid,files in groups.items():
        if (clips/(sid+'.json')).exists():continue
        target=output/'recovery'/uuid.uuid4().hex;target.mkdir(parents=True)
        for p in files:p.replace(target/p.name);moved.append(str(target/p.name))
    return moved
