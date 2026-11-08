"""Token-stream dictionary forcing and silence, including prefix/unknown keys."""
import numpy as np
import pytest
import subprocess
from tern import target
from tern.compiler import build
from ternary.paths import ROOT

from tfs import tools as TL
from tfs.dictionary import Layout, Spec
from tfs.native_dataset import Writer


@pytest.fixture(scope='module')
def tool(tmp_path_factory):
    ts=TL.Toolset.plan(100,['dictionary'],configs={'dictionary':dict(entries=[([10],[20,21]),([10,11],[22]),([12,13,14],[23,24,25]),([15],[20,21])])})
    d=tmp_path_factory.mktemp('dictionary-tool')
    ts.export(d,log=lambda *_:None)
    return TL.Toolset.load(d)


def check(ts, inputs):
    tool=ts.get('dictionary');lay=tool.lay
    writer=Writer(ts)
    writer.put(inputs,True)
    decoder=tool.net.decoder();spec=tool.spec()
    for token in writer.ids:
        want=spec.feed(token)
        code,fire,nf=decoder.step(token)
        assert fire == int(want is not None)
        if want is None:
            assert not code.any() and nf==tool.net.nb
        else:
            assert np.isin(code,[-1,1]).all() and nf==0
            assert tool.net.decode_code(code)==want
    return writer


def test_known_prefix_and_unknown_keys(tool):
    lay=tool.get('dictionary').lay
    for key,result in [([10],[20,21,lay.DONE]),([15],[20,21,lay.DONE]),([10,11],[22,lay.DONE]),([12,13,14],[23,24,25,lay.DONE]),
                       ([10,11,12],[lay.NONE]),([11],[lay.NONE]),([],[lay.NONE])]:
        prefix=[0,5,*lay.call(key)]
        writer=check(tool,prefix)
        assert writer.ids[len(prefix):]==result
        assert writer.mask[len(prefix):]==[0]*len(result)


def test_multi_turn_silence_and_interrupted_call(tool):
    lay=tool.get('dictionary').lay
    a=[0,lay.EQ,5,*lay.call([10]),5,lay.DEFINE,10,lay.DEFINE,12,13,14,lay.EQ,5]
    writer=check(tool,a)
    assert writer.ids.count(lay.NONE)==1 and writer.ids.count(lay.DONE)==2


def test_aliases_share_one_compiled_answer_body(tool):
    answer=next(h for h in tool.get('dictionary').net.heads if h.name=='answer')
    assert len(tool.get('dictionary').lay.entries)==4
    assert len(answer.v)==4  # one position + three unique bodies, not four copies


def test_article_longer_than_old_generation_limit(tmp_path):
    content=list(range(20,90))
    ts=TL.Toolset.plan(100,['dictionary'],configs={'dictionary':dict(entries=[([10],content),([11,12],content)])})
    ts.export(tmp_path,log=lambda *_:None);ts=TL.Toolset.load(tmp_path)
    lay=ts.get('dictionary').lay
    for key in ([10],[11,12]):
        prefix=[0,*lay.call(key)]
        writer=check(ts,prefix)
        assert writer.ids[len(prefix):]==content+[lay.DONE]


def test_invalid_dictionary_metadata():
    for entries in ([],[([1],[2]),([1],[3])],[([],[2])],[([1],[])],[([100],[2])]):
        with pytest.raises(ValueError): Layout(100,entries)


def test_heldout_query_strings_do_not_enter_training():
    import re
    from scripts.research_dictionary.policy import TEST,VALID,TRAIN_PROMPTS
    from scripts.research_dictionary.measure import read_entries
    entries=read_entries()
    training=set(entries)-set(TEST)-set(VALID)
    assert len(training)==35 and len(TEST)==10 and len(VALID)==5
    text='\n'.join(pattern.format(w=word)+' '+entries[word] for word in training for pattern in TRAIN_PROMPTS)
    assert not any(re.search(r'\b'+word+r'\b',text) for word in TEST)


def test_short_validation_file_repeats_whole_documents_with_masks():
    from scripts.research_dictionary.policy import validation_window
    ids=[0,10,11,0];mask=[0,1,0,0]
    values,masks,copies=validation_window(ids,mask)
    assert len(values)>=513 and values==ids*copies and masks==mask*copies
    assert ids==[0,10,11,0] and mask==[0,1,0,0]
    with pytest.raises(ValueError): validation_window([],[])
    with pytest.raises(ValueError): validation_window([0],[0,1])


@pytest.mark.skipif(not target.RUNS_COMPILED,reason='native compiler required')
def test_native_exporter_matches_interpreter(tool,tmp_path):
    source=ROOT/'examples/wire/dictionary_tool_net.tern'
    exe=tmp_path/'export'
    build(source.read_text(),exe,str(source))
    entries=tool.get('dictionary').lay.entries
    data=tmp_path/'input.tsv'
    data.write_text(''.join(','.join(map(str,k))+'\t'+','.join(map(str,v))+'\n' for k,v in entries))
    native=tmp_path/'native';native.mkdir()
    result=subprocess.run([str(exe),'100',str(tool.V),str(data),str(native)],capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    # The module fixture loaded the interpreter artifacts; compare full graph data.
    from tfs.dictionary import DictionaryTool
    interpreted=tmp_path/'interpreted'
    DictionaryTool(100,tool.V,entries).export(interpreted)
    for p in interpreted.iterdir():
        if p.is_file(): assert p.read_bytes()==(native/p.name).read_bytes(),p.name
