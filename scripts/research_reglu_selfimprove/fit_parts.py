"""The fits of size_parts.py extrapolated to the agent (docs/reglu_selfimprove.md, "Sizing")."""
import sys
import json, numpy as np
R=[json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else 'docs/results/reglu_selfimprove/sizing_parts.jsonl')]
def fit(name, f):
    rs=[r for r in R if r['part']==name and 'gates' in r]
    X=np.array([f(*r['args']) for r in rs],float); y=np.array([r['gates'] for r in rs],float)
    c,*_=np.linalg.lstsq(X,y,rcond=None)
    # leave-largest-out
    i=int(np.argmax(y)); m=np.arange(len(y))!=i
    c2,*_=np.linalg.lstsq(X[m],y[m],rcond=None)
    print(f"{name}: coef {np.round(c,1)}  max in-sample err {np.max(np.abs(X@c-y)/y):.2%}  largest held out {(X[i]@c2-y[i])/y[i]:+.2%}")
    return c, f
fl=fit('lin', lambda N,o,i:[N*o*i, o*i, N*o, N*i, o, 1])
fn=fit('norm', lambda N,D:[N*D, N, 1])
fa=fit('attn', lambda T,D,H:[T*(T+1)//2*H, T*D, D*D, T*D*D, 1])
ff=fit('ffn', lambda N,D,F:[N*D*F, N*F*F, N*D*F*F, D*F*F, N*D, 1])
fh=fit('head', lambda N,D,V:[N*D*V, D*V, N*V, N*D, 1])
srm=lambda P,R: 2162.5*P+4663.9*R
def ev(fc,*a): c,f=fc; return float(np.array(f(*a))@c)
V,D,H,F,NL,B,T=85,128,4,8,4,16,40
for B in (16,1):
  N=B*T
  lin_qkv_bwd = ev(fl,N,3*D,D)   # quant+lin+dx+dw (upper bound for qkv: attn lin counted separately below too)
  parts = dict(
    o=NL*ev(fl,N,D,D), qkv=NL*ev(fl,N,3*D,D), attn=NL*B*ev(fa,T,D,H)-NL*B*0, norms=(2*NL+1)*ev(fn,N,D),
    ffn=NL*ev(ff,N,D,F), head=ev(fh,N,D,V),
    srm=srm(V*D+NL*(3*D*D+D*D+2*F*D+D*F*F)+(2*NL+1)*D, V+NL*(3*D+D+2*F+D)+2*NL+1))
  tot=sum(parts.values())
  print('B',B,'tokens',N, {k:f'{v/1e6:.0f}M' for k,v in parts.items()}, f'TOTAL {tot/1e9:.2f}G')
print('--- refined')
for B in (16,1):
    N=B*T
    ffn_lin=NL*(ev(fl,N,2*F,D)+ev(fl,N,D,F*F))
    # codes/pair/l2 per token: ffn part minus its two lins at measured F<=4 sizes, per N*F*F
    rs=[r for r in R if r['part']=='ffn' and 'gates' in r]
    per=[(r['gates']-ev(fl,r['args'][0],2*r['args'][2],r['args'][1])-ev(fl,r['args'][0],r['args'][1],r['args'][2]**2))/(r['args'][0]*(r['args'][2]**2+r['args'][1])) for r in rs]
    extra=NL*N*(F*F+D)*np.mean(per)
    qkv=NL*ev(fl,N,3*D,D); o=NL*ev(fl,N,D,D)
    attn=NL*B*(ev(fa,T,D,H)-ev(fl,T,3*D,D)*0)   # attn part includes a forward-only qkv lin; kept (upper bound)
    norms=(2*NL+1)*ev(fn,N,D); head=ev(fh,N,D,V)
    srmv=srm(V*D+NL*(3*D*D+D*D+2*F*D+D*F*F)+(2*NL+1)*D, V+NL*(3*D+D+2*F+D)+2*NL+1)
    parts=dict(qkv=qkv,o=o,ffn_lins=ffn_lin,ffn_codes=extra,attn=attn,norms=norms,head=head,srm=srmv)
    tot=sum(parts.values())
    print('B',B,{k:f'{v/1e6:.0f}M' for k,v in parts.items()}, f'TOTAL {tot/1e9:.2f}G', 'per-token-ish', round((tot-srmv)/N/1e6,1),'M', 'codes per (N*(F^2+D))', np.round(per,0))
