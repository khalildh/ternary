"""Groups for the two-level head from the trained embedding rows vs the current map (docs/overmann_experiments.md).

The two-level head of next6 (docs/integer_hybrid.md "Two-level head") splits 177,147 tokens into 243 fixed groups of
729, made before training by balanced spherical k-means of the old model's context vectors (phase0/next_groups.py).
The triadic read (examples/triadic_head2.tern) finds the dense pick among the 729 tokens whose codes are nearest the
state 99 % of the time, so tokens with similar trained E rows tend to be the candidates together. Here: a map from
the same balanced k-means (next_groups.balanced_kmeans, the 17 special tokens fixed in group 0 as there) on next6's
own scaled E rows, against the current map, both scored the same way with no training: a group's score is h · the
mean of its members' scaled E rows (a dense bundle). Measured on the positions dumped by `triadic_head2 dump=DIR`:
how often the dense (certified two-level) pick lies in the G best groups; the current map with its trained scorer
(the dumped group scores) as the reference.

    uv run python -m overmann.group_maps runs/next6-slim-full/step_47616 runs/overmann/next6/dump [--iters 15]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from phase0.next_groups import N_SPECIAL, balanced_kmeans, unit


def recall(scores, groups, pick, Gs):
    """Share of positions whose pick's group is among the G highest-scoring groups."""
    order = np.argsort(-scores, axis=1, kind="stable")
    g = groups[pick]
    return {G: float((order[:, :G] == g[:, None]).any(1).mean()) for G in Gs}


def centroid_scores(Er, groups, H, NG):
    C = np.zeros((NG, Er.shape[1]))
    np.add.at(C, groups, Er)
    C /= np.bincount(groups, minlength=NG)[:, None]
    return H @ C.T


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("dump")
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/overmann/next6/group_maps.json")
    a = ap.parse_args(argv)
    ck, dp = Path(a.ckpt), Path(a.dump)
    groups = np.load(ck / "groups.npy") if (ck / "groups.npy").exists() else np.load(ck.parent / "groups.npy")
    groups = groups.astype(np.int64)
    V, NG = len(groups), int(groups.max()) + 1
    S = V // NG
    E = np.load(ck / "E.npy", mmap_mode="r")
    e = np.load(ck / "E.e.npy").astype(np.float64)
    Er = (np.asarray(E, np.float32) / 256) * e[:, None].astype(np.float32)      # the head's rows, scaled
    H = np.load(dp / "h.npy").astype(np.float32)
    gl = np.load(dp / "gl.npy").astype(np.float64)
    pick = np.load(dp / "pick.npy").astype(np.int64)
    Gs = (1, 2, 4, 8)
    res = {"positions": int(len(pick)), "groups": NG, "size": S,
           "current_map_trained_scorer": recall(gl, groups, pick, Gs),
           "current_map_centroid_scorer": recall(centroid_scores(Er, groups, H, NG), groups, pick, Gs)}
    print(json.dumps(res, indent=1), flush=True)
    free = np.arange(N_SPECIAL, V)
    cap = np.full(NG, S)
    cap[0] -= N_SPECIAL
    X = unit(Er[free].astype(np.float32))
    asg, hist = balanced_kmeans(X, NG, cap, a.iters, np.random.default_rng(a.seed), lambda s: print(s, flush=True))
    new = np.zeros(V, np.int64)
    new[free] = asg
    assert (np.bincount(new, minlength=NG) == S).all()
    np.save(Path(a.out).with_name("groups_from_E.npy"), new)
    res["e_map_centroid_scorer"] = recall(centroid_scores(Er, new, H, NG), new, pick, Gs)
    res["e_map_kmeans_cosine"] = [round(h, 4) for h in hist]
    # how much the two maps agree: for the dense picks, the share of picks whose current-map group mates (other picks
    # in the same current group) are also together in the new map is not meaningful as such; report the adjusted
    # agreement of the two partitions instead: the share of token pairs in one current group that share a new group
    rng = np.random.default_rng(1)
    a_ = rng.integers(0, V, 200000)
    b_ = rng.integers(0, V, 200000)
    same_cur = groups[a_] == groups[b_]
    res["pair_agreement"] = {"same_current_also_same_new": float((new[a_] == new[b_])[same_cur].mean()),
                             "chance": 1.0 / NG}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "e_map_kmeans_cosine"}, indent=1))


if __name__ == "__main__":
    main()
