"""A stand-in for `hybrid_int_gen CKPT serve=1` (examples/hybrid_int_gen.tern's line protocol: ready, gen keep= ids= n=
temp=0 stop=, save pre=, load pre=, reset, quit) on the numpy reference decoder, for tests/test_tfs_act.py. It checks
ServePolicy's protocol and cache switching; it is NOT the compiled decoder and proves nothing about CPU / GPU parity."""

import sys

import numpy as np

from tern import intref_hybrid_decode as HD


def main():
    step = sys.argv[1]
    cfg, par = HD.load_params(step)
    d = HD.Decoder(cfg, par, qlevels=HD.qlevels_of(step), window=HD.window_of(step))
    cached = []
    print(f"ready {d.tmax}", flush=True)
    for line in sys.stdin:
        f = line.split()
        if not f:
            continue
        kv = dict(a.split("=", 1) for a in f[1:] if "=" in a)
        if f[0] == "gen":
            keep = int(kv["keep"])
            ids = [int(x) for x in kv["ids"].split(",")]
            if keep > len(cached):
                print("error keep", flush=True)
                continue
            del cached[keep:]
            d.pos = keep
            lg = d.prefill(np.asarray(ids, np.int64).reshape(-1, 1))
            cached += ids
            stop = {int(x) for x in kv.get("stop", "0").split(",")}
            print(f"prefill {len(ids)} 0", flush=True)
            n, out = int(kv.get("n", "64")), []
            for _ in range(n):
                t = int(np.argmax(np.asarray(lg[0], np.int64)))
                if t in stop:
                    break
                out.append(t)
                print(f"t {t}", flush=True)
                lg = d.step([t])
            # the decoder's cache holds every token sampled but the last's successor; serve keeps the reply tokens
            cached += out[:-1] if out else []
            d.pos = len(cached)
            print(f"end max {len(out)} 0 {len(cached)}", flush=True)
        elif f[0] == "save":
            n = int(kv.get("upto", len(cached)))
            np.savez(kv["pre"] + "_cache.npz", KT=d.KT[:, :n], VT=d.VT[:, :n], KS=d.KS[:, :n], VS=d.VS[:, :n],
                     ids=np.asarray(cached[:n], np.int64))
            print(f"saved {n} 0", flush=True)
        elif f[0] == "load":
            z = np.load(kv["pre"] + "_cache.npz")
            n = len(z["ids"])
            d.KT[:] = 0
            d.VT[:] = 0
            d.KS[:] = 0
            d.VS[:] = 0
            d.KT[:, :n], d.VT[:, :n], d.KS[:, :n], d.VS[:, :n] = z["KT"], z["VT"], z["KS"], z["VS"]
            cached[:] = [int(x) for x in z["ids"]]
            d.pos = n
            print(f"loaded {n} 0", flush=True)
        elif f[0] == "reset":
            cached.clear()
            d.pos = 0
            print("reset 0", flush=True)
        elif f[0] == "quit":
            break
        else:                       # as the compiled decoder: an unknown request is refused, not ignored
            print(f"error unknown request {f[0]}", flush=True)


if __name__ == "__main__":
    main()
