import numpy as np,itertools,glob,sys
from common import met
N=sorted({f[4:-6] for f in glob.glob('oof/*_?.npz')});F=sys.argv[1] if len(sys.argv)>1 else '0';M={};y=None
for n in N:
    try: d=[np.load(f'oof/{n}_{k}.npz') for k in F]
    except FileNotFoundError: continue
    M[n]=np.concatenate([q['p'] for q in d]);y=np.concatenate([q['y'] for q in d])
print('n',len(y))
for r in range(1,len(M)+1):
    for c in itertools.combinations(M,r): print(c,*np.round(met(np.mean([M[k] for k in c],0),y),4))
