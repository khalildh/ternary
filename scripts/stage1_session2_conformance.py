"""Sealed supplied-action caller conformance, never a policy-success dataset.

Python builds independent FS/calculator expectations offline. The native caller
executes all production computation in integer Tern/Metal and samples forced
continuations directly from the actual model's constrained grouped readout.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from tfs import calc,echo
from tfs.native import file_sha256
from tfs.session2 import layouts,verify_bundle
from stage1_fs_conformance import Reference

UNKNOWN=-(1<<62)


def build(step,bundle,bundle_identity,out,*,episode='literal-budget'):
    step,bundle,out=map(Path,(step,bundle,out))
    manifest=verify_bundle(bundle,bundle_identity)
    metadata=json.loads((step/'tools.json').read_text())
    lite=layouts(metadata)
    c=lite.get('calc').lay
    fs=Reference(bundle/'canonical_fs');f=fs.lay
    csp=calc.Spec(c)
    e=lite.get('echo').lay
    esp=echo.Spec(lite.get('echo').decl)
    calc_component=manifest['components'].index('calc')
    echo_component=manifest['components'].index('echo')
    masks=lite.M<0
    owner=-1;mode=0;ticket=-1;operation=-1;next_token=None
    calls=0;records=[];tape=[];expected=[];annotations=[]
    def piece(token):
        offset,length=map(int,fs.spans[token])
        return bytes(fs.payload[offset:offset+length])
    def find_piece(content,*,special=False):
        lo=metadata['v0'] if special else 0
        hi=metadata['V'] if special else metadata['v0']
        for token in range(lo,hi):
            if piece(token)==content:return token
        raise ValueError('pinned tokenizer lacks required piece '+repr(content))
    spawn=find_piece(b'<|act_spawn|>',special=True)
    def put(token,role=0,outer=1,*,sampled=False,label=''):
        nonlocal owner,mode,ticket,operation,next_token,calls
        before=owner
        event=[-1,-1,-1,-1,0,0,-1,0,-1,-1,-1,1]
        admission=[0,-1,0,0]
        requested={f.WRITE:(0,0),f.READ:(0,1),f.LIST:(0,2),f.DELETE:(0,3),c.CALC:(1,-1),e.RES:(11,0)}.get(token)
        accepted=False
        current_owner=owner
        actor_enable=int(role==0 and before<0 and (not outer or (requested is None and not masks[token])))
        if outer and role==0 and owner<0 and requested:
            if calls<4:
                calls+=1;ticket=calls;owner,operation=requested;mode=3 if owner==11 else 1;accepted=True
                records.append([ticket,0,1,owner,operation,1])
                admission=[1,ticket,1,0];event[:3]=[owner,operation,ticket]
                current_owner=owner
            else:admission=[0,-1,0,2]
        if token==0 and role==0 and outer and before<0 and not requested:
            fs.feed(0);csp.feed(0);esp.feed(0)
        if owner==0 and (accepted or before==0):
            # Reference performs canonical byte expansion/UTF8 checks, independent
            # of the compiled span/permission/router/controller graphs.
            fs.feed(token,role if outer else 3,ticket)
            event=fs.expected[-1][:12]
            next_token=fs.next
            mode=fs.mode
            if mode==0:
                records[ticket-1][5]=event[4]+1
                owner=-1;ticket=-1;operation=-1
        elif owner==1 and outer and role in (0,1):
            next_token=csp.feed(token)
            if role==0 and token in c.ops:
                operation=list(calc.OPS).index(c.ops[token])
                records[ticket-1][4]=operation
            if role==0 and token==c.EQ:mode=3
            if role==1 and next_token is None:
                status=2 if token==c.ERR else 1
                event[3:6]=[1,status,1 if status==2 else 0]
                records[ticket-1][5]=status+1
                owner=-1;mode=0;ticket=-1;operation=-1
        elif owner==11 and outer and role in (0,1):
            next_token=esp.feed(token)
            if role==1 and next_token is None:
                event[3:6]=[11,1,0]
                records[ticket-1][5]=2
                owner=-1;mode=0;ticket=-1;operation=-1
        # Independent declared-reader semantics: the calc EQ span opener is
        # MODEL-written, then each result token is observed under its source.
        if outer and ((before==1 and role==0 and token==c.EQ) or (before in (0,1) and role==1)):
            esp.feed(token)
        if owner>=0:
            event[6:9]=[owner,mode,ticket];event[11]=0
        if next_token is not None:
            event[9:11]=[owner,manifest['fs_component'] if owner==0 else echo_component if owner==11 else calc_component]
        row=[UNKNOWN]*32
        row[:3]=[token,role,outer]
        row[4]=int(next_token is not None)
        if next_token is not None:row[3]=row[5]=next_token
        row[6:18]=event
        row[18:20]=[current_owner,actor_enable]
        row[20:26]=[calls,calls+1,*admission]
        row[26:29]=[fs.clock,len(csp.toks),owner]
        row[30:32]=[len(tape)+1,mode]
        tape.append([-1 if sampled else token,-1 if sampled else role,outer])
        expected.append(row);annotations.append(label)
    def drain(label):
        while next_token is not None:put(int(next_token),1,sampled=True,label=label)
    put(0,label='BOS once')
    for token in (c.CALC,c.own[1],c.own[2],c.ADD,c.own[3],c.own[4],c.EQ):put(token,label='calc12+34')
    drain('actual GPU sampled calc result')
    if episode=='calc-echo':
        put(e.RES,label='native Echo copies preceding calculator result')
        drain('actual GPU sampled Echo4,6,END')
        assert calls==2 and owner<0
    elif episode!='literal-budget':raise ValueError('unknown caller conformance episode')
    if episode=='literal-budget':
        literal_episode(put,drain,f,c,fs,spawn,find_piece)
    assert calls==(4 if episode=='literal-budget' else 2) and owner<0 and all(record[5] in (2,3) for record in records)
    out.mkdir(parents=True,exist_ok=False)
    np.save(out/'tape.npy',np.array(tape,np.int64));np.save(out/'expected.npy',np.array(expected,np.int64))
    np.save(out/'expected_records.npy',np.array(records,np.int64))
    coverage=['calc positive','Echo declared MODEL boundary and forced-reader composition'] if episode=='calc-echo' else [
        'calc positive','FS write/read shared state','BPE/direct canonical UTF8 key alias',
        'opaque replay between UTF8 fragments','foreign tool and actor markers in native literal body',
        'own marker text with ordinary byte IDs','own nonterminator marker as data','quoted forced copy',
        'bad calculator arguments','exact opener tickets/op resolution/consumed terminals','budget denial']
    result=dict(version=1,episode=episode,scope='supplied-action full-model caller conformance, not learned invocation/actor execution/live I/O',
                step=str(step.resolve()),bundle=str(bundle.resolve()),bundle_manifest_sha256=bundle_identity,
                tokenizer_sha256=json.loads((bundle/'canonical_fs/manifest.json').read_text())['tokenizer_sha256'],
                positions=len(tape),accepted_calls=calls,budget_denials=int(episode=='literal-budget'),
                sampled_continuations=sum(row[0]<0 for row in tape),annotations=annotations,
                tape_sha256=file_sha256(out/'tape.npy'),expected_sha256=file_sha256(out/'expected.npy'),
                expected_records_sha256=file_sha256(out/'expected_records.npy'),coverage=coverage)
    (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def literal_episode(put,drain,f,c,fs,spawn,find_piece):
    put(f.WRITE,label='native write opener')
    put(find_piece(b'key'),label='ordinary BPE path prefix')
    put(int(fs.byte_ids[0xc3]),label='UTF8 partial path')
    put(c.CALC,3,0,label='opaque actor mail inside UTF8 partial')
    put(int(fs.byte_ids[0xa9]),label='UTF8 path completes')
    put(f.TEXT,label='path/body boundary')
    for token in (int(fs.byte_ids[ord('x')]),c.CALC,spawn,f.WRITE):put(token,label='literal foreign/actor/own marker data')
    for byte in b'<|fs_end|>':put(int(fs.byte_ids[byte]),label='ordinary bytes render own END text')
    put(f.END,label='actual raw END delimiter')
    drain('actual GPU sampled write terminal')
    put(f.READ,label='read canonical path alias')
    for byte in 'key\u00e9'.encode():put(int(fs.byte_ids[byte]),label='ordinary canonical path bytes')
    put(f.END,label='read delimiter')
    drain('actual GPU sampled quoted file bytes and DONE')
    for token in (c.CALC,c.own[1],c.DIV,c.own[0],c.EQ):put(token,label='invalid division arguments')
    drain('actual GPU sampled error terminal')
    put(c.CALC,label='fifth opener denied by four-call compiled budget')


def check(directory,actual):
    directory=Path(directory);actual=Path(actual)
    expected=np.load(directory/'expected.npy');got=np.load(actual)
    if got.shape!=expected.shape:raise AssertionError('incomplete Session2 output shape')
    mismatch=(expected!=UNKNOWN)&(got!=expected)
    if mismatch.any():
        row,column=np.argwhere(mismatch)[0]
        raise AssertionError(f'position{row}/column{column}: actual{got[row,column]} expected{expected[row,column]}')
    records=np.load(directory/'expected_records.npy')
    ledger=np.load(str(actual)+'.ledger.npy')
    np.testing.assert_array_equal(ledger[:3],[1,len(records),len(records)+1])
    np.testing.assert_array_equal(ledger[3:3+6*len(records)].reshape(-1,6),records)
    return dict(status='passed',positions=len(got),checked_cells=int(np.count_nonzero(expected!=UNKNOWN)),
                actual_sha256=file_sha256(actual),expected_sha256=file_sha256(directory/'expected.npy'),
                accepted_starts=int(np.count_nonzero(got[:,6]>=0)),consumed_terminals=int(np.count_nonzero(got[:,9]>=0)),
                final_ledger_records=records.tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build')
    for name in ('step','bundle','bundle_identity','out'):b.add_argument(name)
    b.add_argument('--episode',choices=['literal-budget','calc-echo'],default='literal-budget')
    c=sub.add_parser('check');c.add_argument('directory');c.add_argument('actual')
    args=parser.parse_args()
    result=build(args.step,args.bundle,args.bundle_identity,args.out,episode=args.episode) if args.command=='build' else check(args.directory,args.actual)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
