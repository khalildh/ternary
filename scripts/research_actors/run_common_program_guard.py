"""Lease-only pinned common proof phases using the tested shared supervisor."""
import json
import os
from pathlib import Path
import signal
import sys

from ternary.paths import ROOT
from tfs.native import file_sha256

sys.path.insert(0,str(ROOT/'scripts'))
import run_stage1_mixed_pilot_guard as supervisor


def environment(phase):
    env,controlled=supervisor.environment('train' if phase=='gpu' else 'compile',ROOT)
    controlled.update(TERN_GC_MAX_MB='256',TERN_GC_GROWTH='2')
    env.update(controlled)
    return env,controlled


def run(phase,directory,source_sha,probe_sha,staging_sha,cases):
    if phase not in ('stage','gpu'):raise ValueError('phase must be stage or gpu')
    if phase=='stage' and cases:raise ValueError('staging has no native fixture arguments')
    if phase=='gpu' and not cases:raise ValueError('explicit pinned GPU fixture names required')
    out=Path(directory)
    if phase=='stage' and staging_sha!='-':raise ValueError('fresh staging has no prior manifest pin')
    if phase=='gpu' and file_sha256(out/'staging.json')!=staging_sha:raise ValueError('approved staging pin changed')
    suffix=phase+('-'+'-'.join(cases) if cases else '')
    receipt=Path(str(out)+'.'+suffix+'-guard.json')
    log=Path(str(out)+'.'+suffix+'-guard.log')
    if receipt.exists() or log.exists() or (phase=='stage' and out.exists()):
        raise ValueError('preserve terminal/partial evidence; choose a fresh version')
    source=ROOT/'scripts/research_actors'/('stage_common_program.py' if phase=='stage' else 'execute_common_program.py')
    probe=ROOT/'examples/actor_common_program_probe.tern'
    if file_sha256(source)!=source_sha or file_sha256(probe)!=probe_sha:raise ValueError('approved source pins changed')
    limit=3*1024**3 if phase=='stage' else 6*1024**3
    command=[sys.executable,str(source),str(out),*cases]
    env,controlled=environment(phase)
    # The shared supervisor stops below25%; this profile additionally refuses
    # equality. Preserve the actual reading in the receipt rather than remapping
    #25 to another measurement. Observer failure remains bounded and fail closed.
    original=supervisor.free_percent
    observed=[]
    def strict_free():
        value=original();observed.append(value)
        if value<=25:raise MemoryError('strict25% free-memory floor: '+str(value))
        return value
    def interrupted(number,frame):raise InterruptedError('supervisor signal '+str(number))
    previous={number:signal.signal(number,interrupted) for number in (signal.SIGINT,signal.SIGTERM)}
    supervisor.free_percent=strict_free
    try:
        evidence=supervisor.run_child(command,cwd=ROOT,env=env,log=log,seconds=90,cap_kib=limit//1024,require_metal=phase=='gpu')
    finally:
        supervisor.free_percent=original
        for number,handler in previous.items():signal.signal(number,handler)
    result=dict(status='exited' if evidence['code']==0 and evidence['stop'] is None and not evidence['leftover_group_pids'] else 'stopped',
        phase=phase,command=command,returncode=evidence['code'],stop_reason=evidence['stop'],seconds=evidence['seconds'],
        min_free_percent=min(observed) if observed else evidence['min_free_percent'],peak_group_rss_bytes=evidence['peak_group_rss_kib']*1024,
        limits=dict(seconds=90,group_rss_bytes=limit,free_percent_strictly_above=25),
        leftovers_after_cleanup=evidence['leftover_group_pids'],source_sha256=source_sha,probe_sha256=probe_sha,
        approved_staging_sha256=staging_sha,effective_environment=controlled,supervisor=evidence,
        supervisor_sha256=file_sha256(Path(supervisor.__file__)),
        inherited_gpu_controls={key:os.environ.get(key) for key in ('TERN_DEVICE','TERN_NO_GPU','TERN_GPU_LOG','TERN_METAL_LOG')})
    if (out/'staging.json').exists():result['staging_sha256']=file_sha256(out/'staging.json')
    receipt.write_text(json.dumps(result,indent=2)+'\n')
    if result['status']!='exited':raise RuntimeError(result)
    return result


if __name__=='__main__':
    print(json.dumps(run(*sys.argv[1:6],sys.argv[6:]),indent=2))
