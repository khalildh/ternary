# Tiny CPU test: char LM (vocab 64), flat vs factored heads; numpy, manual gradients, Adam.
import numpy as np, glob, sys, time
V=64; D=64; CTX=5; EMB=16; H=128
txt = "".join(open(f, errors="ignore").read() for f in sorted(glob.glob(str(__import__("pathlib").Path(__file__).resolve().parents[3] / "docs" / "*.md"))))
b = np.frombuffer(txt.encode("utf-8","ignore"), dtype=np.uint8)
cnt = np.bincount(b, minlength=256); order = np.argsort(-cnt)
m = np.full(256, V-1); m[order[:V-1]] = np.arange(V-1)   # top 63 bytes, rest -> OOV id 63
ids = m[b].astype(np.int64)
n_tr = int(len(ids)*0.9); tr, va = ids[:n_tr], ids[n_tr:]
print(f"text {len(ids)/1e6:.1f}M chars, OOV {cnt[order[V-1:]].sum()/len(b)*100:.2f}%")

def levels_of(kind, perm):
    # returns list of (K, n_nodes, node_fn, child_fn) per level; node_fn/child_fn take leaf ids (perm[token])
    if kind=="flat":   return [(64,1,lambda l:0*l,lambda l:l)]
    if kind=="tree4":  return [(4,1,lambda l:0*l,lambda l:l//16),(4,4,lambda l:l//16,lambda l:(l//4)%4),(4,16,lambda l:l//4,lambda l:l%4)]
    if kind=="two8":   return [(8,1,lambda l:0*l,lambda l:l//8),(8,8,lambda l:l//8,lambda l:l%8)]
    if kind=="prod8":  return [(8,1,lambda l:0*l,lambda l:l//8),(8,1,lambda l:0*l,lambda l:l%8)]
    if kind=="tree2":  return [(2,2**i,lambda l,i=i:l>>(6-i),lambda l,i=i:(l>>(5-i))&1) for i in range(6)]
    raise ValueError(kind)

def run(kind, seed, steps=1500, B=256, lr=2e-3, perm_kind="freq"):
    rng = np.random.default_rng(seed)
    perm = np.arange(V) if perm_kind=="freq" else rng.permutation(V)   # ids are frequency-ordered already
    lv = levels_of(kind, perm)
    P = {"E": rng.normal(0,0.1,(V,EMB)), "W1": rng.normal(0,1/np.sqrt(CTX*EMB),(CTX*EMB,H)), "b1": np.zeros(H),
         "W2": rng.normal(0,1/np.sqrt(H),(H,D)), "b2": np.zeros(D)}
    for i,(K,nn,_,_) in enumerate(lv):
        P[f"R{i}"] = rng.normal(0,1/np.sqrt(D),(nn,K,D)); P[f"c{i}"] = np.zeros((nn,K))
    rows = sum(nn*K for K,nn,_,_ in lv); rows_path = sum(K for K,_,_,_ in lv)
    M = {k:np.zeros_like(v) for k,v in P.items()}; S = {k:np.zeros_like(v) for k,v in P.items()}
    def fwd(x):   # x: (N, CTX+1)
        e = P["E"][x[:,:CTX]].reshape(len(x),-1); a1 = e@P["W1"]+P["b1"]; z1=np.tanh(a1); h = z1@P["W2"]+P["b2"]
        return e,z1,h
    def head(h, y, grad):
        l = perm[y]; loss=0.0; dh=np.zeros_like(h); G={}
        for i,(K,nn,nf,cf) in enumerate(lv):
            nd=nf(l); ch=cf(l); R=P[f"R{i}"][nd]; lg=np.einsum('nkd,nd->nk',R,h)+P[f"c{i}"][nd]
            lg-=lg.max(1,keepdims=True); p=np.exp(lg); p/=p.sum(1,keepdims=True)
            loss += -np.log(p[np.arange(len(y)),ch]+1e-30).sum()
            if grad:
                dl=p; dl[np.arange(len(y)),ch]-=1; dl/=len(y)
                dh += np.einsum('nk,nkd->nd',dl,R)
                dR=np.zeros_like(P[f"R{i}"]); np.add.at(dR, nd, dl[:,:,None]*h[:,None,:]); G[f"R{i}"]=dR
                dc=np.zeros_like(P[f"c{i}"]); np.add.at(dc, nd, dl); G[f"c{i}"]=dc
        return loss/len(y), dh, G
    t0=time.time()
    for st in range(1,steps+1):
        idx = rng.integers(0, len(tr)-CTX-1, B); x = tr[idx[:,None]+np.arange(CTX+1)]
        e,z1,h = fwd(x); y=x[:,CTX]
        loss,dh,G = head(h,y,True)
        G["W2"]=z1.T@dh; G["b2"]=dh.sum(0); dz1=dh@P["W2"].T; da1=dz1*(1-z1**2)
        G["W1"]=e.T@da1; G["b1"]=da1.sum(0); de=(da1@P["W1"].T).reshape(B,CTX,EMB)
        dE=np.zeros_like(P["E"]); np.add.at(dE, x[:,:CTX], de); G["E"]=dE
        lr_t = lr*min(1,st/200)*(0.5*(1+np.cos(np.pi*st/steps))*0.9+0.1)
        for k in P:
            g=G[k]; M[k]=0.9*M[k]+0.1*g; S[k]=0.999*S[k]+0.001*g*g
            P[k]-=lr_t*(M[k]/(1-0.9**st))/(np.sqrt(S[k]/(1-0.999**st))+1e-8)
    # eval
    nv=60000; idx=np.arange(0,len(va)-CTX-1, max(1,(len(va)-CTX-1)//nv))[:nv]; x=va[idx[:,None]+np.arange(CTX+1)]
    _,_,h=fwd(x); vl,_,_=head(h,x[:,CTX],False)
    return vl, rows, rows_path, time.time()-t0

kinds = sys.argv[1].split(",") if len(sys.argv)>1 else ["flat","two8","tree4","prod8"]
seeds = [0,1,2]
for perm_kind in ["freq","rand"]:
  for kind in kinds:
    if kind in ("flat","prod8") and perm_kind=="rand": continue
    r=[]
    for s in seeds:
        r.append(run(kind,s,perm_kind=perm_kind)); print(f"  {kind} {perm_kind} seed {s}: {r[-1][0]:.4f} {r[-1][3]:.0f}s", flush=True)
    v=np.array([x[0] for x in r])
    print(f"{kind:6s} perm={perm_kind:4s} rows={r[0][1]:3d} rows/pos={r[0][2]:3d} val nats/char {v.mean():.4f} ± {v.std():.4f}  ({' '.join(f'{a:.4f}' for a in v)})  {r[0][3]:.0f}s/run", flush=True)
