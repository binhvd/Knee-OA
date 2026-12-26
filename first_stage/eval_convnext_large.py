"""Re-evaluate the earlier ConvNeXt-Large (CORAL) network and save per-image logits.
Transforms follow knee2/299/test.ipynb."""
import sys,glob,os,numpy as np,cv2,torch,random,time
import torch.nn as nn, albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision import models
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import accuracy_score as ac,f1_score as f1,cohen_kappa_score as ck
data,ckd,out=sys.argv[1:4]
random.seed(0);np.random.seed(0)
N=[A.Normalize(mean=(0.485,0.456,0.406),std=(0.229,0.224,0.225)),ToTensorV2()]
H=[A.Resize(299,299),A.CLAHE(clip_limit=2.0,tile_grid_size=(8,8),p=1.0)]
base=A.Compose(H+N)
tta=A.Compose(H+[A.HorizontalFlip(p=0.5),A.Affine(scale=(0.96,1.04),translate_percent={"x":(-0.015,0.015),"y":(-0.015,0.015)},rotate=(-4,4),shear=(-1,1),border_mode=cv2.BORDER_CONSTANT,fill=0,p=0.7)]+N,seed=0)
m=models.convnext_large(weights=None); m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,4)
m.load_state_dict(torch.load(f'{ckd}/convnext_large_coral_299_fastselect_best.pth',map_location='cpu',weights_only=True)); m.cuda().eval()
def run(imgs,t):
    o=[]
    with torch.no_grad():
        for i in range(0,len(imgs),128):
            x=torch.stack([t(image=z)['image'] for z in imgs[i:i+128]]).cuda(); o.append(m(x).cpu().numpy())
    return np.concatenate(o)
res={}
for s in('test','auto_test'):
    p=[q for c in range(5) for q in sorted(glob.glob(f'{data}/{s}/{c}/*.png'))]; y=np.array([int(q.split('/')[-2]) for q in p])
    with ThreadPoolExecutor(16) as ex: imgs=list(ex.map(lambda q:cv2.cvtColor(cv2.imread(q,0),cv2.COLOR_GRAY2RGB),p))
    a=run(imgs,base); b=np.mean([run(imgs,tta) for _ in range(16)],0)
    for n,l,f in(('plain',a,'no_tta'),('tta16',b,'tta')):
        for tn,th in(('default',np.zeros(4)),('tuned',np.load(f'{ckd}/convnext_large_coral_299_fastselect_thresholds_{f}.npy'))):
            q=(l>th).sum(1); print(s,n,tn,round(ac(y,q),4),round(f1(y,q,average='macro'),4),round(ck(y,q,weights='quadratic'),4),flush=True)
    res|={s+'_plain':a,s+'_tta':b,s+'_y':y,s+'_id':np.array([os.path.basename(q) for q in p])}
np.savez(out,**res)
