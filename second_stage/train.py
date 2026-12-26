"""Patient-grouped 5-fold training on the 6,604 non-test images. Never reads the test folders.
Fixed schedule; the weights kept are the moving average after the last epoch."""
import timm.optim
import argparse,time,json,math,copy,numpy as np,torch,timm,torch.nn.functional as F
from common import *
a=argparse.ArgumentParser()
a.add_argument('--name');a.add_argument('--model');a.add_argument('--size',type=int,default=384);a.add_argument('--bs',type=int,default=32)
a.add_argument('--lr',type=float,default=5e-5);a.add_argument('--ep',type=int,default=8);a.add_argument('--loss',default='ce');a.add_argument('--dp',type=float,default=.2)
a.add_argument('--ld',type=float,default=1.);a.add_argument('--folds',default='0,1,2,3,4');a.add_argument('--seed',type=int,default=0)
o=a.parse_args(); dev='cuda'; torch.cuda.set_per_process_memory_fraction(.27); torch.backends.cuda.matmul.allow_tf32=True
x,y,ids=load('train'); assert len(y)==6604; fo=folds(y,ids)
X=torch.from_numpy(x).to(dev); Y=torch.from_numpy(y).to(dev)
def prep(b,cfg,size,aug):
    b=b.float()[:,None]/255
    n=len(b)
    if aug:
        r=lambda s:(torch.rand(n,device=dev)*2-1)*s
        t=r(math.radians(12)); sc=1+r(.12); fl=torch.where(torch.rand(n,device=dev)<.5,-1.,1.); c,s=torch.cos(t)/sc,torch.sin(t)/sc
        M=torch.stack([torch.stack([c*fl,-s,r(.08)],1),torch.stack([s*fl,c,r(.08)],1)],1)
        b=F.grid_sample(b,F.affine_grid(M,(n,1,size,size),align_corners=False),mode='bicubic',padding_mode='zeros',align_corners=False).clamp(0,1)
        b=b**torch.exp(r(.35))[:,None,None,None]; m=b.mean((1,2,3),keepdim=True); b=((b-m)*(1+r(.25))[:,None,None,None]+m+r(.1)[:,None,None,None]).clamp(0,1)
    elif size!=299: b=F.interpolate(b,(size,size),mode='bicubic',align_corners=False).clamp(0,1)
    mu,sd=[torch.tensor(cfg[k],device=dev).view(1,3,1,1) for k in('mean','std')]
    return (b.expand(-1,3,-1,-1)-mu)/sd
G=torch.arange(5,device=dev).float()
def lossf(l,t):
    if o.loss=='ce': return F.cross_entropy(l,t,label_smoothing=.1)
    s=torch.softmax(-(G[None]-t[:,None].float()).abs()*2.,1)   # ordinal soft labels
    return -(s*F.log_softmax(l,1)).sum(1).mean()
def predict(m,cfg,idx):
    m.eval(); r=[]
    with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
        for i in range(0,len(idx),64):
            b=prep(X[idx[i:i+64]],cfg,o.size,False); r.append((m(b).float().softmax(1)+m(b.flip(3)).float().softmax(1))/2)
    return torch.cat(r).cpu().numpy()
for k in map(int,o.folds.split(',')):
    out=I/f'oof/{o.name}_{k}.npz'
    if out.exists(): continue
    torch.manual_seed(1000*o.seed+k); np.random.seed(1000*o.seed+k); t0=time.time()
    kw={'img_size':o.size} if any(q in o.model for q in('vit','swin','eva')) and 'maxvit' not in o.model else {}
    m=timm.create_model(o.model,pretrained=True,num_classes=5,**({'drop_path_rate':o.dp} if o.dp else {}),**kw).to(dev); cfg=m.pretrained_cfg
    pg=timm.optim.param_groups_layer_decay(m,weight_decay=.05,layer_decay=o.ld,no_weight_decay_list=m.no_weight_decay() if hasattr(m,'no_weight_decay') else ())
    H={id(p) for p in m.get_classifier().parameters()}; pp=[]
    for g in pg:
        for h in(0,1):
            q=[p for p in g['params'] if (id(p) in H)==bool(h)]
            if q: pp.append(dict(params=q,weight_decay=g['weight_decay'],lr=o.lr*g['lr_scale']*(1+4*h),base=o.lr*g['lr_scale']*(1+4*h)))
    pg=pp; print('min/max lr',min(g['lr'] for g in pg),max(g['lr'] for g in pg),flush=True)
    opt=torch.optim.AdamW(pg,fused=True); ema=copy.deepcopy(m).eval()
    tr=np.where(fo!=k)[0]; va=np.where(fo==k)[0]; n=len(tr)//o.bs; T=n*o.ep; W=n; st=0
    for e in range(o.ep):
        m.train(); q=np.random.permutation(tr); L=0.
        for i in range(n):
            f=st/W if st<W else .5*(1+math.cos(math.pi*(st-W)/(T-W)))
            for g in opt.param_groups: g['lr']=g['base']*f
            j=torch.from_numpy(q[i*o.bs:(i+1)*o.bs]).to(dev)
            with torch.autocast('cuda',torch.bfloat16): l=m(prep(X[j],cfg,o.size,True))
            z=lossf(l.float(),Y[j]); opt.zero_grad(set_to_none=True); z.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); st+=1; L+=z.item()
            d=min(.998,st/(st+20))
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()),list(m.parameters()),1-d)
                for u,v in zip(ema.buffers(),m.buffers()): u.copy_(v)
        print(o.name,k,e,round(L/n,4),*np.round(met(predict(ema,cfg,va),y[va]),4),round(time.time()-t0),'s',flush=True)
    p=predict(ema,cfg,va); np.savez(out,p=p,idx=va,y=y[va],id=ids[va]); torch.save({'args':vars(o),'sd':{a:b.half() if b.is_floating_point() else b for a,b in ema.state_dict().items()}},I/f'ckpt/{o.name}_{k}.pt')
    print('DONE',o.name,k,*np.round(met(p,y[va]),4),'peakGB',round(torch.cuda.max_memory_allocated()/1e9,1),flush=True); del m,ema,opt
