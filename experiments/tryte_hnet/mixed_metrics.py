"""Strict reference comparisons for generated mixed-frontend development probes.

The native driver supplies only the user prompt. Ground truth is read here after
generation, never by the sampler. Reference equality is intentionally stricter
than semantic equivalence; successful ticket counts alone are not task accuracy.
"""
from pathlib import Path
import numpy as np


def workflow_metrics(data: Path, out: Path):
    docs=np.load(data/'documents.npy'); ends=np.load(data/'prompt_end.npy')
    ids=np.load(data/'legacy_ids.npy'); modes=np.load(data/'native_mode.npy')
    roles=np.load(data/'source_roles.npy'); offsets=np.load(data/'legacy_offsets.npy')
    symbols=np.load(data/'symbols.npy'); controls=np.load(data/'controls.npy')
    rows=[]
    for local,case in enumerate(np.load(out/'cases.npy')):
        index=int(case[0]); begin=int(ends[index]); end=int(docs[index,1])
        gold=np.column_stack((ids[begin:end],roles[begin:end]))[modes[begin:end]==1]
        trace=np.load(out/f'trace_{local}.npy')[:int(case[2])]
        actual=trace[:,:2]
        common=min(len(gold),len(actual)); prefix=0
        while prefix<common and np.array_equal(gold[prefix],actual[prefix]):prefix+=1
        ledger=np.load(out/f'ledger_{local}.npy'); count=int(ledger[1])
        records=ledger[3:3+6*count].reshape(-1,6)
        prose=np.load(out/f'prose_{local}.npy')[:,0]
        gold_prose=np.concatenate([symbols[offsets[i]:offsets[i+1]] for i in range(begin,end) if modes[i]==0]) if np.any(modes[begin:end]==0) else np.array([],dtype=np.int64)
        emitted=np.load(out/f'symbols_{local}.npy'); frames=emitted[emitted[:,0]>=0]
        valid=0
        for frame in frames:
            if frame[0] not in (256,257) or frame[4]!=258 or not np.all((frame[1:4]>=259)&(frame[1:4]<=514)):continue
            token=int(frame[1]-259)+256*int(frame[2]-259)+65536*int(frame[3]-259)
            if token<len(controls) and frame[0]==256+int(controls[token]!=0):valid+=1
        stopped=int(case[5])==1
        exact_native=np.array_equal(actual,gold)
        exact_prose=np.array_equal(prose,gold_prose)
        rows.append(dict(case=index,status=int(case[5]),stopped=stopped,
            consumed_model_frames=int(np.count_nonzero(trace[:,1]==0)),
            consumed_forced_frames=int(np.count_nonzero(trace[:,1]==1)),
            assembled_frames=len(frames),structurally_valid_assembled_frames=valid,
            rejected_symbols=np.load(out/f'rejected_{local}.npy').tolist(),
            charged_calls=count,successful_compiled_tickets=int(np.count_nonzero(records[:,5]==2)),
            ledger=records.tolist(),native_reference_events=len(gold),exact_native_prefix_events=prefix,
            native_reference_exact=exact_native,raw_answer_reference_exact=exact_prose,
            strict_complete_reference=bool(stopped and exact_native and exact_prose),
            first_native_model_token=int(actual[np.flatnonzero(actual[:,1]==0)[0],0]) if np.any(actual[:,1]==0) else None,
            prefill_seconds=float(case[7]),generation_seconds=float(case[8]),raw_generated_bytes=len(prose)))
    return dict(status='completed',scope='model-selected, prompt-only; strict exact native/prose reference, not semantic equivalence',
                cases=rows,path=str(out))
