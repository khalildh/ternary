import pytest

from tfs import ref,tools,disk


def replay(layout,call):
    spec = ref.Spec(layout)
    result = []
    for token in [0,*call]:
        forced = spec.feed(token)
        while forced is not None:
            result.append(forced)
            forced = spec.feed(forced)
    return spec,result


def test_legacy_default_and_opt_in_path64_preserve_ids():
    old = tools.FsTool(300,600)
    wide = tools.FsTool(300,600,path_slots=64)
    assert old.config() == {}
    assert wide.config() == {'path_slots':64}
    assert old.tokens() == wide.tokens()
    assert old.S == wide.S == 139
    for length in (16,64,65):
        path = list(range(1,length+1))
        call = [wide.lay.WRITE,*path,wide.lay.TEXT,90,91,wide.lay.END]
        legacy,_ = replay(old.lay,call)
        spec,result = replay(wide.lay,call)
        assert not legacy.files
        if length <= 64:
            assert result == [wide.lay.new(0)]
            assert list(spec.files[0][0]) == path
        else:
            assert result == [wide.lay.ERR] and not spec.files
    ts = tools.Toolset.plan(300,['fs'],configs={'fs':{'path_slots':64}})
    row = ts.meta()['tools'][0]
    assert row['path_slots'] == 64 and row['S'] == 139


def test_path_bound_validation_and_explicit_image_limit(tmp_path):
    for invalid in (0,65,True,1.5):
        with pytest.raises(ValueError,match='path_slots'):
            ref.Layout(300,path_slots=invalid)
    files = [(tuple(range(1,65)),(90,91))]
    with pytest.raises(AssertionError):
        disk.save(tmp_path/'legacy.tfs',300,files)
    disk.save(tmp_path/'wide.tfs',300,files,path_slots=64)
    image = disk.Image(tmp_path/'wide.tfs')
    assert image.v0 == 300
