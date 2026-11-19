"""Offline export of bounded compiled request capture; never issues I/O."""
import os
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from ternary.paths import ROOT
from tfs.actor_artifact import normalize
from tfs.native import file_sha256


def export(directory, dns, http, vocabulary, capability=7, maximum=256):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    wire = directory/'wire'
    wire.mkdir()
    result = subprocess.run([sys.executable,'-m','tern',
        str(ROOT/'examples/wire/skill_provider_capture_export.tern'),str(wire),
        str(capability),str(maximum),str(dns.SEND),str(http.SEND)],
        cwd=ROOT,env=os.environ | {'TERN_NO_GPU':'1','TERN_DEVICE':'cpu'},
        capture_output=True,text=True,timeout=120)
    if result.returncode:
        raise RuntimeError(result.stdout+result.stderr)
    features = np.zeros((vocabulary,8),np.int64)
    features[:,2:4] = -1
    features[[dns.Q4,dns.T4],0] = 1
    features[http.REQ,1] = 1
    for token, byte in dns.byte_of.items():
        features[token,2] = byte
    for token, byte in http.byte_of.items():
        features[token,3] = byte
    features[dns.IP4,4] = 1
    features[dns.IP6,5] = 1
    features[dns.GO,6] = 1
    features[[dns.Q6,dns.T6,http.TLS],7] = 1
    state = maximum+12
    artifact = normalize(wire,directory/'capture.npy',feature_wires=np.load(wire/'feature_w.npy'),
                         features=features,token_input=state+1)
    metadata = dict(format='native-provider-capture-v1',state_cells=state,maximum_request_bytes=maximum,
                    capability=capability,artifact_sha256=artifact['sha256'],vocabulary=vocabulary,
                    profile='IPv4 HTTP-only fixture; fields captured from admitted forced native stream',
                    token_input=state+1,source_roles='MODEL/opaque tokens do not capture bytes',
                    source_sha256=file_sha256(ROOT/'examples/wire/skill_provider_capture.tern'))
    (directory/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return metadata
