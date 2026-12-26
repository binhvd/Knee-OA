"""Out-of-fold comparison on the 6,604 training and validation images (patient bootstrap)."""
import numpy as np,sys
from common import I
def tab(pat): return {i:(q,t) for k in range(5) for z in[np.load(I/pat.format(k))] for i,q,t in zip(z['id'],z['p'],z['y'])}
T={'old recipe D201':'oof_f1_{}.npz','new recipe D201':'oof/d201_lr3_{}.npz','EFF':'oof/eff_ord_{}.npz','CNL':'oof/cnl_ord_{}.npz','CNL ce':'oof/cnl_ce_{}.npz'}
P={}; ids=None
for n,p in T.items():
    try: t=tab(p)
    except FileNotFoundError: print('missing',n); continue
    ids=ids or sorted(t); y=np.array([t[i][1] for i in ids]); P[n]=np.array([t[i][0] for i in ids])
P['CNL+EFF']=(P['CNL']+P['EFF'])/2; P['CNL+EFF+D201new']=(P['CNL']+P['EFF']+P['new recipe D201'])/3
g=np.unique([i[:7] for i in ids],return_inverse=True)[1]; R=np.random.default_rng(1); G=g.max()+1
W=[np.bincount(R.integers(0,G,G),minlength=G)[g] for _ in range(2000)]; w2=(np.arange(5)[:,None]-np.arange(5))**2
def sc(h,w=None):
    m=np.bincount(y*5+h,weights=w,minlength=25).reshape(5,5).astype(float); t=m.sum(); r,q=m.sum(1),m.sum(0)
    return np.array([np.trace(m)/t,(2*np.diag(m)/(r+q)).mean(),1-(w2*m).sum()/(w2*np.outer(r,q)/t).sum()])
H={n:p.argmax(1) for n,p in P.items()}; B={n:np.array([sc(h,w) for w in W]) for n,h in H.items()}
for n in H: print(f'{n:18}',sc(H[n]).round(4),'acc CI',np.percentile(B[n][:,0],[2.5,97.5]).round(4),'g1 recall %.3f'%(H[n][y==1]==1).mean())
for a,b in(('new recipe D201','old recipe D201'),('EFF','new recipe D201'),('CNL','new recipe D201'),('CNL','EFF'),('CNL','CNL ce'),('CNL+EFF','CNL'),('CNL+EFF','new recipe D201'),('CNL+EFF','old recipe D201'),('CNL+EFF+D201new','CNL+EFF')):
    if a in H and b in H: print(a,'-',b,(sc(H[a])-sc(H[b])).round(4),np.percentile(B[a]-B[b],[2.5,97.5],0).round(4).T.tolist())
