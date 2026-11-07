"""No training: syntax/JSON/integrity checks and optional NumPy executor smoke."""
from pathlib import Path
import ast, json, hashlib, sys
root=Path(__file__).resolve().parent
records=json.loads((root/'SNAPSHOT_MANIFEST.json').read_text())['files']
for rec in records:
 p=root/rec['path']; assert len(p.read_bytes())==rec['bytes']; assert hashlib.sha256(p.read_bytes()).hexdigest()==rec['sha256'],p
for p in root.rglob('*.py'): ast.parse(p.read_text(),filename=str(p))
for p in root.rglob('*.json'): json.loads(p.read_text())
if (root/'registry_circuit.py').exists():
 sys.path.insert(0,str(root))
 from registry_circuit import load, describe_tool, list_tools, FIELDS, ID_BITS
 from executor import execute, truth
 W=load(str(root/'registry_v2.npz')); tools=json.loads((root/'manifests.json').read_text())['v2']; by={t['id']:t for t in tools}
 assert list_tools(W)==sorted(by)
 for i in range(2**ID_BITS):
  assert describe_tool(W,i)==(None if i not in by else {k:by[i][k] for k in FIELDS})
 n=0
 for t in tools:
  for a in range(-3,9):
   for b in range(1,6):
    x,y=(a,b) if t['order']=='xy' else (b,a)
    status,value=execute(W,f"CALL {t['id']} ({x},{y})")
    assert status=='OK' and value==truth(t['verb'],t['mod'],a,b)
    n+=1
 print(f"PASS syntax, JSON, hashes, {2**ID_BITS} registry IDs, {n} executor cases")
else: print('PASS syntax, JSON, snapshot hashes')
