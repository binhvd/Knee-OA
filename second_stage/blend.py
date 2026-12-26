import numpy as np
from common import met,I
L=lambda pat:[np.load(I/pat.format(k)) for k in range(5)]
def tab(pat): return {i:(q,t) for z in L(pat) for i,q,t in zip(z['id'],z['p'],z['y'])}
C,E,D=tab('oof/cnl_ord_{}.npz'),tab('oof/eff_ord_{}.npz'),tab('oof_f1_{}.npz'); ids=sorted(C); assert set(ids)==set(D)==set(E)
y=np.array([C[i][1] for i in ids]); assert (y==[D[i][1] for i in ids]).all(); c,e,d=[np.array([t[i][0] for i in ids]) for t in(C,E,D)]
g=np.unique([i[:7] for i in ids],return_inverse=True)[1]; J=[np.where(g==j)[0] for j in range(g.max()+1)]; rng=np.random.default_rng(0)
B=[np.concatenate([J[j] for j in rng.integers(0,len(J),len(J))]) for _ in range(1000)]
ref=((c+e)/2).argmax(1)==y
for n,p in{'C':c,'E':e,'D':d,'C+E':(c+e)/2,'C+D':(c+d)/2,'C+E+D':(c+e+d)/3}.items():
    h=p.argmax(1)==y; z=[h[b].mean()-ref[b].mean() for b in B]; print(n,np.round(met(p,y),4),'acc minus C+E: %.4f'%(h.mean()-ref.mean()),np.percentile(z,[2.5,97.5]).round(4))
