import numpy as np
import data
from paths import WORK
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
st, f = data.stories(), data.facts()
out = dict(stories_memory=[x["memory"] for x in st], stories_query=[x["query"] for x in st],
           facts_memory=[x["memory"] for x in f], facts_question=[x["question"] for x in f], facts_cloze=[x["cloze"] for x in f])
WORK.mkdir(parents=True, exist_ok=True)
np.savez(WORK / "minilm.npz", **{k: m.encode(v, normalize_embeddings=True, batch_size=64) for k, v in out.items()})
print("ok", {k: len(v) for k, v in out.items()})
