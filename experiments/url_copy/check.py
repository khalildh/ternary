# verify left-padded greedy == unpadded greedy on a random model
import torch,exp,random
tr,sp,_=exp.make_data(); tok=exp.CharTok(); torch.manual_seed(0)
m=exp.GPT(len(tok.itos)).to(exp.DEV)
exs=sp['val_ord'][:40]
a=exp.greedy(m,tok,exs); b=[exp.greedy(m,tok,[e])[0] for e in exs]
print('match',sum(x==y for x,y in zip(a,b)),'/',len(a))
import time;t=time.time();exp.greedy(m,tok,sp['val_ord']);print('val300 greedy s',time.time()-t)
