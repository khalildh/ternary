"""DATA PREP (box). Public-domain Project Gutenberg texts (Project Gutenberg License; public domain in the USA):
  pg1342 Pride and Prejudice (Austen)  https://www.gutenberg.org/cache/epub/1342/pg1342.txt
  pg1661 Adventures of Sherlock Holmes (Doyle)  https://www.gutenberg.org/cache/epub/1661/pg1661.txt
Body = text strictly between the '*** START OF' and '*** END OF' marker lines (license header/footer removed).
Tokens: lowercase; a-z -> 0..25; any whitespace run -> 26 (space); every other character -> 27 ('other'). V = 28.
Splits (contiguous, disjoint): Austen train [0, 0.80), pilot [0.80, 0.85), test [0.85, 1.0); Doyle: only test [0.80, 1.0) used (OOD book)."""
import hashlib, json, re, numpy as np
def body(path):
    L = open(path, encoding="utf-8").read().splitlines()
    a = next(i for i, l in enumerate(L) if l.startswith("*** START OF")); b = next(i for i, l in enumerate(L) if l.startswith("*** END OF"))
    return "\n".join(L[a + 1:b])
def tok(s):
    s = re.sub(r"\s+", " ", s.lower()).strip(); return np.array([ord(c) - 97 if "a" <= c <= "z" else (26 if c == " " else 27) for c in s], np.int8)
if __name__ == "__main__":
    out, meta = {}, {"vocab": "a-z=0..25, space=26, other=27", "files": {}}
    for name, f in (("austen", "data_raw/pg1342.txt"), ("doyle", "data_raw/pg1661.txt")):
        t = tok(body(f)); n = len(t); meta["files"][name] = {"raw_sha256": hashlib.sha256(open(f, "rb").read()).hexdigest(), "n_tokens": n}
        if name == "austen":
            out["austen_train"], out["austen_pilot"], out["austen_test"] = t[:int(.8 * n)], t[int(.8 * n):int(.85 * n)], t[int(.85 * n):]
        else: out["doyle_test"] = t[int(.8 * n):]
    for k, v in out.items(): meta[k] = {"n": int(len(v)), "sha256": hashlib.sha256(v.tobytes()).hexdigest()}
    np.savez_compressed("tokens.npz", **out); json.dump(meta, open("data_meta.json", "w"), indent=1); print(json.dumps(meta, indent=1))
