# does the patient's other knee add information? nested: fitted across patient groups on out-of-fold predictions
import numpy as np
from common import met
from sklearn.linear_model import LogisticRegression
P=[];
for k in range(5):
    q=[np.load(f'oof/{n}_{k}.npz') for n in('cnl_ord','eff_ord')]; P.append((np.mean([z['p'] for z in q],0),q[0]['y'],q[0]['id'],np.full(len(q[0]['y']),k)))
p,y,i,f=[np.concatenate(z) for z in zip(*P)]
ix={a:j for j,a in enumerate(i)}; o=np.array([ix.get(a[:7]+('R' if a[7]=='L' else 'L')+a[8:],-1) for a in i]); print('have other knee',(o>=0).mean())
l=np.log(p+1e-4); ol=np.where((o>=0)[:,None],l[o],0)
for n,X in(('own only',l),('own+other knee',np.c_[l,ol])):
    r=np.zeros_like(p)
    for k in range(5): r[f==k]=LogisticRegression(C=.1,max_iter=2000).fit(X[f!=k],y[f!=k]).predict_proba(X[f==k])
    print(n,np.round(met(r,y),4))
print('plain mean',np.round(met(p,y),4))
