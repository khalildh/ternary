"""Shared definitions. Reuses paraphrase/lang.py wording, the frozen registry_v2.npz and the typed executor.
INTERFACE EXTENSION (new here, not in the earlier prototypes): a multi-step action loop with actions
call(slot, x_ref, y_ref) | ask(clause) | result(ref), plus latent reason_more steps before each action.
Values are handled by reference (n1,n2,n3 = request numbers in text order; r1,r2 = returned values)."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "paraphrase")); sys.path.insert(0, ROOT)
from lang import VERB_P, MOD_P, TRAIN_FRAMES, HELD_FRAMES, definition
from registry_circuit import load, describe_tool, list_tools
from executor import execute, truth
W = load(os.path.join(ROOT, "registry_v2.npz"))
MAN = json.load(open(os.path.join(ROOT, "manifests.json")))["v2"]; CAT = {t["id"]: t["cat"] for t in MAN}
VIEW = [(i, describe_tool(W, i)) for i in list_tools(W) if CAT[i] in ("train", "heldout_combo")]
SEEN = sorted({(d["verb"], d["mod"]) for i, d in VIEW if CAT[i] == "train"})
NEW = sorted({(d["verb"], d["mod"]) for i, d in VIEW if CAT[i] == "heldout_combo"})
REFS = ["n1", "n2", "n3", "r1", "r2"]
DELIM = ", and after that ,"
K = 6
