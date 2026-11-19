"""Opt-in bounded reads of actual exported C SSA values, without graph execution.

Preparation copies a verified package and changes only entry.c. Capture is at
successful tick completion: SSA wires retain their original values. It neither
patches values nor changes the existing reglu_step ABI.
"""
import argparse
from array import array
import ctypes
import json
from pathlib import Path
import shutil

from .reglu_export_runtime import Program, sha

MAX_CAPTURE = 1024


def instrument(source, destination, *, objects=False):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    m = json.loads((source / 'manifest.json').read_text())
    if m['format'] != 'standalone-reglu-c-v1' or 'value_capture' in m:
        raise ValueError('requires an export without value capture')
    for name, digest in m['files'].items():
        p = (source / name).resolve()
        if not p.is_relative_to(source) or sha(p) != digest:
            raise ValueError('source identity: ' + name)
    entry = (source / 'src/entry.c').read_text()
    signature = 'int reglu_step(const int64_t *input,uint64_t n,int64_t *output,uint64_t m){'
    if entry.count(signature) != 1 or entry.count('free(v);return 0;}') != 1:
        raise ValueError('unrecognized entry source')
    body = entry[entry.index(signature):]
    body = body.replace(signature, 'int reglu_step_capture(const int64_t *input,uint64_t n,int64_t *output,uint64_t m,const uint32_t *ids,uint64_t k,int64_t *values){' +
        f'\nif(k>{MAX_CAPTURE}||(k&&(!ids||!values)))return -2;\nfor(uint64_t i=0;i<k;i++)if(ids[i]>={m["wires"]})return -2;', 1)
    body = body.replace('free(v);return 0;}', 'for(uint64_t i=0;i<k;i++)values[i]=v[ids[i]];\nfree(v);return 0;}')
    destination.mkdir(parents=True, exist_ok=False)
    for name in m['files']:
        p = destination / name
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, p)
    (destination / 'src/entry.c').write_text(entry + '\n' + body)
    m['value_capture'] = dict(format='native-value-capture-v1', maximum=MAX_CAPTURE,
        parent_manifest_sha256=sha(source / 'manifest.json'), instrumenter_sha256=sha(__file__),
        semantics='Read selected immutable SSA cells after a successful native tick; no value interventions.')
    m['files'] = {name: sha(destination / name) for name in m['files']}
    (destination / 'manifest.json').write_text(json.dumps(m, indent=2) + '\n')
    if objects and (source / 'objects').exists():
        shutil.copytree(source / 'objects', destination / 'objects')
    return m['value_capture']


class CaptureProgram(Program):
    def __init__(self, directory):
        super().__init__(directory)
        self.maximum = self.manifest['value_capture']['maximum']
        i64 = ctypes.POINTER(ctypes.c_int64)
        self.library.reglu_step_capture.argtypes = [i64, ctypes.c_uint64, i64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64, i64]
        self.library.reglu_step_capture.restype = ctypes.c_int

    def step(self, values):
        if hasattr(self, "capture_wires"):
            output, self.captured_values = self.capture_values(values, self.capture_wires)
            return output
        return super().step(values)

    def capture_values(self, values, wires):
        if len(values) != self.nf or len(wires) > self.maximum:
            raise ValueError('capture bounds')
        if any(type(w) is not int or not 0 <= w < self.manifest['wires'] for w in wires):
            raise ValueError('wire bounds')
        data = array('q', map(int, values))
        output = array('q', [0]) * self.ny
        captured = array('q', [0]) * len(wires)
        status = self.library.reglu_step_capture((ctypes.c_int64*self.nf).from_buffer(data), self.nf,
            (ctypes.c_int64*self.ny).from_buffer(output), self.ny,
            (ctypes.c_uint32*len(wires))(*wires), len(wires),
            (ctypes.c_int64*len(wires)).from_buffer(captured))
        if status:
            raise ArithmeticError(f'native capture error {status}')
        return output, captured


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source'); p.add_argument('destination'); p.add_argument('--objects', action='store_true')
    a = p.parse_args()
    print(json.dumps(instrument(a.source, a.destination, objects=a.objects)))
