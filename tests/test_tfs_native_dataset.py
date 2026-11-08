"""The dataset uses the complete oracle and actual tokenizer IDs, never uint16 wrapping."""
from tfs import ref,tools as TL
from tfs.native_dataset import Writer


def test_full_composite_oracle_writes_priority_and_forced_masks():
    ts = TL.Toolset.plan(70, ["fs", "calc"])
    lay = ts.get("calc").lay
    w = Writer(ts)
    w.put([0])
    w.put(lay.call(12, "add", 34), True)
    forced = [t for t,m in zip(w.ids,w.mask) if not m][1:]
    assert forced == [lay.digits[4],lay.digits[6],lay.DONE]
    assert w.forced_by == {"calc": 3}
    # Copying a stored literal calculator call is a filesystem response; priority
    # must keep its bytes quoted, as the final all-toolset runtime does.
    fs = ts.get("fs").lay
    payload = lay.call(1,"add",2)
    w = Writer(ts)
    # Mount through the reference disk so the bytes are literal input, rather
    # than a model-written tool call inside a filesystem write.
    w.specs[0] = ref.Spec(fs, {(1,):tuple(payload)})
    w.put([0,fs.WRITE,1,fs.MOUNT,fs.END])
    w.put([fs.READ,1,fs.END],True)
    assert w.forced_by["fs"] > 0
    assert w.ids[-1] == fs.DONE
