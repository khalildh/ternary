import numpy as np
from tfs import neural_request_head as N, actor_mid_data as D


def test_full_table_not_selected_instruction_context():
    p=dict(instructions={5:(15,2),78:(89,0)},stop=90)
    memory=N.table(p,123)
    assert len(memory)==10
    a=N.context(memory,5,3,0);b=N.context(memory,78,3,0)
    assert a[:-3]==b[:-3]
    assert a[-3:]==[N.NODE+5,D.NUM+3,D.BOOK_A]
    for triple in ([N.NODE+5,15,D.NUM+2],[N.NODE+78,89,D.NUM],[N.NODE+90,D.RET,D.PAD]):
        assert any(memory[i:i+3]==triple for i in (1,4,7))


def test_generation_uses_only_decoder_tokens(monkeypatch):
    # Deliberately invalid/high-ID output must survive unmasked generation.
    wanted=[D.ASK,130,D.NUM+29,D.GO]
    class Decoder:
        def __init__(self,*args,**kw):self.i=0
        def out(self):
            x=np.zeros((1,N.V),np.int64);x[0,wanted[self.i]]=100;return x
        def prefill(self,tokens):return self.out()
        def step(self,tokens):self.i+=1;return self.out()
    def forbidden(*args,**kw):raise AssertionError('host request formatter used')
    monkeypatch.setattr(N.HD,'Decoder',Decoder)
    monkeypatch.setattr(N,'target',forbidden)
    monkeypatch.setattr(N,'leaf',forbidden)
    monkeypatch.setattr(D,'encoded',forbidden)
    assert N.generate(None,None,[D.BOS,99,15,25],5,3,0)==wanted


def test_payload_selection_uses_neural_logits(monkeypatch):
    memory=N.payload_memory(dict(instructions={5:(15,2)},stop=90))
    predictions=iter([88,7]);seen=[]
    def query(tr,tok,anchor,depth):
        seen.append(tok.copy())
        out=np.zeros((1,1,128),np.int64);out[0,0,next(predictions)]=10
        return out
    monkeypatch.setattr(N,'query_logits',query)
    assert N.read_payload(None,memory,5)==[88,7]
    assert len(seen)==2 and all(len(x)==129 for x in seen)
    # The selected memory contains (15,2), yet the neural predictions (88,7)
    # are passed through. No direct memory lookup repairs them.
    assert seen[0][5]==15 and seen[1][5]==2


def test_payload_generator_has_no_protocol_formatter(monkeypatch):
    wanted=[D.ASK,127,D.GO]
    monkeypatch.setattr(N,'read_payload',lambda *args:[88,7])
    def decode(cfg,params,prefix):
        assert prefix==[D.BOS,88,D.NUM+7,D.QEND,D.NUM+3,D.BOOK_A]
        return wanted
    def forbidden(*args,**kw):raise AssertionError('host formatter used')
    monkeypatch.setattr(N,'decode',decode)
    monkeypatch.setattr(N,'target',forbidden)
    monkeypatch.setattr(N,'leaf',forbidden)
    monkeypatch.setattr(D,'encoded',forbidden)
    assert N.payload_generate(None,None,None,None,5,3,0)==wanted
