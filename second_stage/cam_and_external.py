"""Grad-CAM on the OAI test split and zero-shot prediction on Gornale, for one architecture (5 networks)."""
import sys,torch,timm,numpy as np,torch.nn.functional as F,cv2
from common import *
n=sys.argv[1]; torch.cuda.set_per_process_memory_fraction(.2)
g=np.load(I/'gornale.npz'); gx,gy=g['x'],g['y']; x,y,ids=load('test'); C=0; GP=[]; TP=0
def nets():
    for k in range(5):
        c=torch.load(I/f'ckpt/{n}_{k}.pt',map_location='cpu',weights_only=True)
        m=timm.create_model(c['args']['model'],pretrained=False,num_classes=5); m.load_state_dict(c['sd']); yield m.cuda().eval()
def prep(m,b):
    mu,sd=[torch.tensor(m.pretrained_cfg[q]).view(1,3,1,1).cuda() for q in('mean','std')]
    return (F.interpolate(torch.from_numpy(b).cuda().float()[:,None]/255,(384,384),mode='bicubic',align_corners=False).clamp(0,1).expand(-1,3,-1,-1)-mu)/sd
P=np.load(I/'test_cnl_ord.npz')['test'].mean(0)+np.load(I/'test_eff_ord.npz')['test'].mean(0); pred=P.argmax(1)
for m in nets():
    o=[]
    with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
        for i in range(0,len(gx),64):
            b=prep(m,gx[i:i+64]); o.append(((m(b).float().softmax(1)+m(b.flip(3)).float().softmax(1))/2).cpu().numpy())
    GP.append(np.concatenate(o)); cam=[]
    for i in range(0,len(x),48):
        with torch.no_grad(),torch.autocast('cuda',torch.bfloat16): f=m.forward_features(prep(m,x[i:i+48]))
        f=f.detach().float().requires_grad_(True); l=m.forward_head(f); t=torch.from_numpy(pred[i:i+48]).cuda()
        G,=torch.autograd.grad(l.gather(1,t[:,None]).sum(),f); a=F.relu((G.mean((2,3),keepdim=True)*f).sum(1)); cam.append((a/a.amax((1,2),keepdim=True).clamp_min(1e-6)).detach().cpu().numpy())
    C=C+np.concatenate(cam)/5
np.savez(I/f'extra_{n}.npz',gornale=np.stack(GP),gornale_y=gy,cam=C.astype('float32')); print(n,'cam',C.shape)
