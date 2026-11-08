import time,torch,exp,torch.nn.functional as F
m=exp.GPT(500).to(exp.DEV);opt=torch.optim.AdamW(m.parameters())
x=torch.randint(0,500,(64,200),device=exp.DEV)
for i in range(30):
  if i==10: torch.mps.synchronize(); t=time.time()
  l=m(x).float().mean(); opt.zero_grad(); l.backward(); opt.step()
torch.mps.synchronize(); print('step ms',(time.time()-t)/20*1000)
with torch.no_grad():
  x=torch.randint(0,500,(300,150),device=exp.DEV); torch.mps.synchronize(); t=time.time()
  for i in range(10): m(x)[:,-1].argmax(-1).tolist()
  print('fwd300x150 ms',(time.time()-t)/10*1000)
