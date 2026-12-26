import numpy as np
from common import met,I
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
N={'F1':5,'F2':3,'F3':3,'F4':3,'F5':2,'F6':2,'F7':2}; c,e=[np.load(I/f'test_{n}.npz') for n in('cnl_ord','eff_ord')]; W=lambda n:np.load(I.parent/f'first_stage/probs/{n}.npz',allow_pickle=True)
s='test'; ids=[str(i) for i in c['test_id']]; y=c['test_y']
def al(z,k=s):
    ix={str(i):j for j,i in enumerate(z['test_id'])}; return z[k][[ix[i] for i in ids]]
f2=[al(W(f'F2_{i}')) for i in range(3)]; old=np.mean([np.mean([al(W(f'{f}_{i}')) for i in range(n)],0) for f,n in N.items()],0)
C,E=c[s].mean(0),e[s].mean(0); new=(C+E)/2; cn=np.eye(5)[(al(W('CNL'),'test_tta')>0).sum(1)]
g=np.unique([i[:7] for i in ids],return_inverse=True)[1]; J=[np.where(g==j)[0] for j in range(g.max()+1)]; R=np.random.default_rng(1)
wt=[np.bincount(R.integers(0,len(J),len(J)),minlength=len(J))[g] for _ in range(2000)]
w2=(np.arange(5)[:,None]-np.arange(5))**2
def sc(h,w=None):
    m=np.bincount(y*5+h,weights=w,minlength=25).reshape(5,5).astype(float); t=m.sum(); r,q=m.sum(1),m.sum(0)
    return np.array([np.trace(m)/t,(2*np.diag(m)/(r+q)).mean(),1-(w2*m).sum()/(w2*np.outer(r,q)/t).sum()])
H=lambda p:p.argmax(1); B=lambda hs:np.array([np.mean([sc(h,w) for h in hs],0) for w in wt]); bn=B([H(new)])
print('NEW',sc(H(new)).round(4),np.percentile(bn,[2.5,97.5],0).round(4).T.tolist(),'se',bn.std(0).round(4))
for n,hs in {'mean single cnl':[H(p) for p in c[s]],'mean single eff':[H(p) for p in e[s]],'CNLx5':[H(C)],'EFFx5':[H(E)],'F2 mean single':[H(p) for p in f2],'OLD':[H(old)],'CNL old':[H(cn)],'NEW+OLD':[H((new+old)/2)]}.items():
    q=np.mean([sc(h) for h in hs],0); b=B(hs); d=sc(H(new))-q; a=H(new)==y; z=hs[0]==y; u,v=int((a&~z).sum()),int((~a&z).sum())
    print(f'{n:16}',q.round(4),'se',b.std(0).round(4),'diff',d.round(4),np.percentile(bn-b,[2.5,97.5],0).round(4).T.tolist(),f'{u}/{v} p={binomtest(u,u+v).pvalue:.4f}' if len(hs)==1 else '')
m=y<2
for n,p in(('new',new),('old',old)): h=H(p); print(n,'AUC0v1 %.3f'%roc_auc_score(y[m],(p[:,1]/(p[:,0]+p[:,1]))[m]),'AUC>=2 %.3f'%roc_auc_score(y>=2,p[:,2:].sum(1)),'within1 %.4f'%(abs(h-y)<=1).mean(),'errs',(h!=y).sum(),'by2',(abs(h-y)==2).sum(),'>2',(abs(h-y)>2).sum(),'MAE %.3f'%abs(h-y).mean(),'0/1 merged %.3f'%(np.maximum(h,1)==np.maximum(y,1)).mean(),'max prob conf %.3f'%p.max(1).mean())
G=[np.load(I/f'extra_{n}.npz') for n in('cnl_ord','eff_ord')]; gy=G[0]['gornale_y']; gp=(G[0]['gornale'].mean(0)+G[1]['gornale'].mean(0))/2
from sklearn.metrics import confusion_matrix
print('gornale zero-shot',np.round(met(gp,gy),4),[np.round(met(z['gornale'].mean(0),gy),3).tolist() for z in G]);print(confusion_matrix(gy,gp.argmax(1)))
