"""Read native Metal mapping traces and guard metadata; no model computation."""
import argparse
import json
from pathlib import Path
import re

PATTERN=re.compile(r'Metal heap window stride=(\d+) index=(\d+) length=(\d+) '
                   r'retained_windows=(\d+) retained_window_bytes=(\d+) device_allocated_bytes=(\d+)')


def summarize(directory):
    directory=Path(directory)
    rows=[tuple(map(int,m.groups())) for m in PATTERN.finditer((directory/'stderr.log').read_text())]
    intervals=sorted((stride*index,stride*index+length) for stride,index,length,*_ in rows)
    merged=[]
    for lo,hi in intervals:
        if merged and lo<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],hi)
        else:merged.append([lo,hi])
    result={'guard':json.loads((directory/'execution.json').read_text()),
            'trace_records':len(rows),
            'heap_window_resource_bytes':max((r[4] for r in rows),default=0),
            'heap_window_unique_address_bytes':sum(hi-lo for lo,hi in merged),
            'maximum_observed_device_allocated_bytes':max((r[5] for r in rows),default=0),
            'scope':'Device allocation sampled when a persistent window is created; address/resource bytes are not physical RSS or an exact peak Metal allocation.'}
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('guard_directory',type=Path)
    a=p.parse_args()
    print(json.dumps(summarize(a.guard_directory),indent=2))
