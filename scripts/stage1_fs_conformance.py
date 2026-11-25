"""Offline independent canonical-FS conformance tape and native report checker.

Supplied calls are semantic/kernel conformance, never natural policy evidence.
The production runtime does not import this module or execute Python references.
"""
import argparse
import codecs
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from tfs import ref,tools


class Reference:
    def __init__(self,profile):
        self.meta=json.loads((Path(profile)/'manifest.json').read_text())
        self.lay=tools.FsLayout(self.meta['token_lo'],path_slots=64)
        self.spec=ref.Spec(self.lay,strict=False)
        codec=Path(profile)/'codec'
        self.spans=np.load(codec/'token_piece_offsets.npy')
        self.payload=np.load(codec/'token_piece_bytes.npy')
        self.byte_ids=np.load(codec/'byte_token_ids.npy')
        self.mode,self.op,self.ticket=0,-1,-1
        self.decoder=codecs.getincrementaldecoder('utf8')('strict')
        self.field_bytes=0
        self.clock=0
        self.next=None
        self.rows=[]
        self.expected=[]
        self.coverage=[]

    def physical(self,token):
        self.clock+=1
        self.next=self.spec.feed(int(token))

    def reset(self):
        for token in (self.lay.WRITE,self.lay.END,self.lay.ERR):
            self.physical(token)
        assert self.next is None
        self.mode,self.op,self.ticket=0,-1,-1
        self.field_bytes=0
        self.decoder.reset()

    def feed(self,token,role=0,ticket=41):
        l=self.lay
        event=[-1,-1,-1,-1,0,0,-1,0,-1,-1,-1,1]
        abort=0
        openop={l.WRITE:0,l.READ:1,l.LIST:2,l.DELETE:3}.get(token)
        if role==1:
            assert self.mode==3 and token==self.next
            self.physical(token)
            if self.next is None:
                event[3:6]=[0,2 if token==l.ERR else 1,1 if token==l.ERR else 0]
                self.mode,self.op,self.ticket=0,-1,-1
        elif role in (0,5):
            if self.mode==0:
                if openop is not None:
                    self.mode,self.op,self.ticket=1,openop,ticket
                    self.field_bytes=0
                    self.decoder.reset()
                    if role==0:event[0:3]=[0,openop,ticket]
                    self.physical(token)
                elif role==0 and not l.is_special(token):
                    self.physical(token)
            elif self.mode in (1,2):
                boundary=token==l.END or (self.mode==1 and self.op==0 and token==l.TEXT)
                if boundary:
                    try:self.decoder.decode(b'',final=True)
                    except UnicodeDecodeError:abort=100
                    if not abort:
                        self.physical(token)
                        self.field_bytes=0
                        self.decoder.reset()
                        self.mode=3 if token==l.END else 2
                else:
                    off,length=map(int,self.spans[token])
                    limit=64 if self.mode==1 else self.meta['payload_bytes']
                    if self.field_bytes+length>limit:
                        abort=101
                    else:
                        for byte in self.payload[off:off+length]:
                            try:self.decoder.decode(bytes([int(byte)]),final=False)
                            except UnicodeDecodeError:
                                abort=100
                                break
                            self.physical(int(self.byte_ids[int(byte)]))
                        self.field_bytes+=length
            if abort:
                self.reset()
                event[3:6]=[0,2,abort]
        if self.mode:
            event[6:9]=[0,self.mode,self.ticket]
            event[11]=0
        if self.next is not None:
            event[9:11]=[0,self.meta['component_id']]
        partial=self.decoder.getstate()[0]
        needed=0 if not partial else (2 if partial[0]<224 else 3 if partial[0]<240 else 4)-len(partial)
        self.rows.append([token,role,1,ticket])
        self.expected.append([*event,int(self.next is not None),-1 if self.next is None else self.next,
                              self.clock,self.op,self.mode,self.ticket,self.field_bytes,needed,0])

    def put(self,tokens,role=0,ticket=41):
        for token in tokens:
            assert self.next is None
            self.feed(token,role,ticket)
            while self.next is not None:
                self.feed(self.next,1,ticket)


def build(profile,tokenizer_file,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    r=Reference(profile);l=r.lay
    raw=json.loads(Path(tokenizer_file).read_text());raw['added_tokens']=[]
    ordinary=Tokenizer.from_str(json.dumps(raw))
    base=r.meta['vocabulary']
    def enc(text):
        result=ordinary.encode(text,add_special_tokens=False).ids
        assert all(token<l.v0 for token in result)
        return result
    def byte_ids(text):return [int(r.byte_ids[b]) for b in text.encode()]
    r.put([0])
    key64='folder/'+'a'*55+'é'
    assert len(key64.encode())==64
    text='<|fs_end|><|fs_write|><|fs_end|>é'
    r.put([l.WRITE,*enc(key64),l.TEXT,*enc(text),l.END],ticket=41)
    r.put([l.READ,*byte_ids(key64),l.END],role=5,ticket=51)
    r.coverage.append('64-byte direct-BPE write/common-byte read; repeated own-END/WRITE text; UTF8')
    key16='notes/abcdefghij'
    assert len(key16.encode())==16
    r.put([l.WRITE,*byte_ids(key16),l.TEXT,*enc('value'),l.END],role=5,ticket=52)
    r.put([l.READ,*enc(key16),l.END],ticket=42)
    r.coverage.append('16-byte common-byte write/direct-BPE read')
    # Partial raw byte pieces survive an opaque actor token and complete UTF8.
    r.put([l.WRITE,int(r.byte_ids[0xc3])],ticket=43)
    r.feed(l.WRITE,3,43)
    r.put([int(r.byte_ids[0xa9]),l.TEXT,*enc('ok'),l.END],ticket=43)
    r.put([l.READ,*byte_ids('é'),l.END],role=5,ticket=53)
    r.put([l.READ,*byte_ids('e\u0301'),l.END],role=5,ticket=54)
    r.coverage.append('opaque replay between UTF8 fragments; exact bytes without NFC')
    r.put([l.WRITE,*enc('b'*65)],ticket=44)
    assert r.mode==0  # overlong path abort/reset before any commit
    r.put([l.END],ticket=44)  # idle raw END must not enter the parser
    r.put([l.WRITE,int(r.byte_ids[0xc3]),int(r.byte_ids[ord('a')])],ticket=45)
    assert r.mode==0
    r.put([l.WRITE,*enc('recover'),l.TEXT,l.READ,l.TEXT,*enc('done'),l.END],ticket=46)
    r.put([l.READ,*byte_ids('recover'),l.END],role=5,ticket=55)
    r.coverage.append('65-byte failure; invalid UTF8; parser reset/recovery; raw nonterminator markers rendered as text')
    np.save(out/'tape.npy',np.asarray(r.rows,np.int64));np.save(out/'expected.npy',np.asarray(r.expected,np.int64))
    meta=dict(kind='supplied canonical FS conformance; no model-policy claim',positions=len(r.rows),
              fs_byte_positions=r.clock,coverage=r.coverage,source_profile_sha256=hashlib.sha256((Path(profile)/'manifest.json').read_bytes()).hexdigest(),
              tokenizer_sha256=hashlib.sha256(Path(tokenizer_file).read_bytes()).hexdigest(),
              tape_sha256=hashlib.sha256((out/'tape.npy').read_bytes()).hexdigest(),
              expected_sha256=hashlib.sha256((out/'expected.npy').read_bytes()).hexdigest(),vocabulary=base)
    (out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta


def build_episodes(profile,tokenizer_file,out):
    """Three independent sessions, with all cross-call state kept per episode."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    raw=json.loads(Path(tokenizer_file).read_text())
    special_ids={row['content']:row['id'] for row in raw.get('added_tokens',[])}
    raw['added_tokens']=[]
    ordinary=Tokenizer.from_str(json.dumps(raw))
    records=[]
    for episode in (1,2,3):
        r=Reference(profile);l=r.lay
        def enc(text):
            result=ordinary.encode(text,add_special_tokens=False).ids
            assert all(token<l.v0 for token in result)
            return result
        def byte_ids(text):return [int(r.byte_ids[b]) for b in text.encode()]
        r.put([0])
        if episode==1:
            key='a'*64
            r.put([l.WRITE,*enc(key),l.TEXT,*enc('x'),l.END],ticket=41)
            r.put([l.READ,*byte_ids(key),l.END],role=5,ticket=51)
            r.coverage=['64-byte direct-BPE write/common-byte read in one persistent context']
        elif episode==2:
            key='é/'+'a'*13
            assert len(key.encode())==16
            text='<|fs_end|><|calc|><|fs_end|>'
            r.put([l.WRITE,int(r.byte_ids[0xc3])],ticket=42)
            r.feed(l.WRITE,3,42)
            r.put([int(r.byte_ids[0xa9]),*enc('/'+'a'*13),l.TEXT,*enc('<|fs_end|>'),
                   special_ids['<|calc|>'],*enc('<|fs_end|>'),l.END],ticket=42)
            r.put([l.READ,*byte_ids(key),l.END],role=5,ticket=52)
            r.put([l.READ,*enc('e\u0301/'+'a'*13),l.END],ticket=43)
            r.coverage=['16-byte UTF8 direct/common alias','opaque insertion between UTF8 fragments',
                        'repeated own-END and foreign calculator marker text stored/copied',
                        'decomposed Unicode key remains a different exact-byte identity']
        else:
            r.put([l.WRITE,*enc('b'*65)],ticket=44)
            assert r.mode==0
            r.put([l.END],ticket=44)
            r.put([l.WRITE,int(r.byte_ids[0xc3]),int(r.byte_ids[ord('a')])],ticket=45)
            assert r.mode==0
            r.put([l.WRITE,*enc('ok'),l.TEXT,l.READ,l.TEXT,*enc('done'),l.END],ticket=46)
            r.put([l.READ,*byte_ids('ok'),l.END],role=5,ticket=56)
            r.coverage=['65-byte path failure','invalid UTF8 reset','idle raw END ignored',
                        'same context recovery after both errors','raw nonterminator FS markers rendered as text']
        directory=out/f'episode{episode}';directory.mkdir(parents=True,exist_ok=True)
        np.save(directory/'tape.npy',np.asarray(r.rows,np.int64))
        np.save(directory/'expected.npy',np.asarray(r.expected,np.int64))
        meta=dict(episode=episode,kind='supplied native FS conformance; no model-policy claim',
                  positions=len(r.rows),fs_byte_positions=r.clock,coverage=r.coverage,
                  source_profile_sha256=hashlib.sha256((Path(profile)/'manifest.json').read_bytes()).hexdigest(),
                  tokenizer_sha256=hashlib.sha256(Path(tokenizer_file).read_bytes()).hexdigest(),
                  tape_sha256=hashlib.sha256((directory/'tape.npy').read_bytes()).hexdigest(),
                  expected_sha256=hashlib.sha256((directory/'expected.npy').read_bytes()).hexdigest(),
                  vocabulary=r.meta['vocabulary'])
        assert meta['positions']<=80 and meta['fs_byte_positions']<=180,meta
        (directory/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
        records.append(meta)
    (out/'manifest.json').write_text(json.dumps(records,indent=2)+'\n')
    return records


def check(directory,actual):
    expected=np.load(Path(directory)/'expected.npy');actual=np.load(actual)
    np.testing.assert_array_equal(actual,expected)
    return dict(positions=len(actual),all21_columns_exact=True,
                accepted_native_calls=int(np.count_nonzero(actual[:,0]>=0)),
                forced_positions=int(np.count_nonzero(actual[:,12])),
                error_codes=sorted(set(map(int,actual[actual[:,4]==2,5]))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('build');prep.add_argument('profile');prep.add_argument('tokenizer');prep.add_argument('out')
    episodes=sub.add_parser('episodes');episodes.add_argument('profile');episodes.add_argument('tokenizer');episodes.add_argument('out')
    verify=sub.add_parser('check');verify.add_argument('directory');verify.add_argument('actual')
    args=parser.parse_args()
    result=(build(args.profile,args.tokenizer,args.out) if args.command=='build' else
            build_episodes(args.profile,args.tokenizer,args.out) if args.command=='episodes' else check(args.directory,args.actual))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
