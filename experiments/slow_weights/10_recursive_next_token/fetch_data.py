"""Fetch the two public-domain Project Gutenberg texts (Project Gutenberg License; public domain in the USA),
verify the exact bytes used by the official run, then rebuild tokens.npz with prepare_data.py and check that the
rewritten split metadata is byte-identical to the committed data_meta.json (restored if not)."""
import hashlib, os, subprocess, sys, urllib.request
os.chdir(os.path.dirname(os.path.abspath(__file__)))
WANT = {1342: "3f6bb9d6f78e0293b56acd4714dd68cb7d6d1d293402031ce9d5a216bcaf9d75",
        1661: "922e2a12ccb43a4c9544c260b2166c6ad2097aeb5957faeee113f173bb857cd0"}
os.makedirs("data_raw", exist_ok=True)
for n, h in WANT.items():
    f = f"data_raw/pg{n}.txt"
    if not os.path.exists(f):
        urllib.request.urlretrieve(f"https://www.gutenberg.org/cache/epub/{n}/pg{n}.txt", f)
    got = hashlib.sha256(open(f, "rb").read()).hexdigest()
    if got != h: sys.exit(f"{f}: sha256 {got} != expected {h} (Gutenberg may have revised the file)")
print("raw texts verified")
meta = open("data_meta.json", "rb").read()
subprocess.run([sys.executable, "prepare_data.py"], check=True, stdout=subprocess.DEVNULL)
if open("data_meta.json", "rb").read() != meta:
    open("data_meta.json", "wb").write(meta); sys.exit("split hashes differ from data_meta.json")
print("tokens.npz rebuilt; split hashes match data_meta.json")
