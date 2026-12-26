import os,pathlib,numpy as np,cv2
from concurrent.futures import ThreadPoolExecutor
D=pathlib.Path(__file__).resolve().parent.parent/'data/KneeXrayData/ClsKLData/kneeKL299'
I=pathlib.Path(__file__).resolve().parent
def load(split):
    p=[q for c in range(5) for q in sorted((D/split/str(c)).glob('*.png'))]
    y=np.array([int(q.parent.name) for q in p]); ids=np.array([q.name for q in p])
    with ThreadPoolExecutor(16) as ex: x=np.stack(list(ex.map(lambda q:cv2.imread(str(q),0),p)))
    return x,y,ids
def folds(y,ids,seed=0):
    from sklearn.model_selection import StratifiedGroupKFold
    f=np.zeros(len(y),int); g=np.array([i[:7] for i in ids])
    for k,(_,v) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(y,y,g)): f[v]=k
    return f
def met(p,y):
    from sklearn.metrics import accuracy_score,f1_score,cohen_kappa_score
    h=p.argmax(1); return accuracy_score(y,h),f1_score(y,h,average='macro'),cohen_kappa_score(y,h,weights='quadratic')
