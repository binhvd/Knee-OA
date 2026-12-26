import sys,torch,timm,numpy as np,torch.nn.functional as F
from common import *
n=sys.argv[1]; out=I/f'test_{n}.npz'; assert not out.exists(); torch.cuda.set_per_process_memory_fraction(.15); r={}
for s in('test','auto_test'):
    x,y,ids=load(s); r|={s:[],s+'_y':y,s+'_id':ids}
    for k in range(5):
        c=torch.load(I/f'ckpt/{n}_{k}.pt',map_location='cpu',weights_only=True); a=c['args']
        m=timm.create_model(a['model'],pretrained=False,num_classes=5); m.load_state_dict(c['sd']); m.cuda().eval(); g=m.pretrained_cfg
        mu,sd=[torch.tensor(g[q]).view(1,3,1,1).cuda() for q in('mean','std')]; o=[]
        with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
            for i in range(0,len(x),64):
                b=torch.from_numpy(x[i:i+64]).cuda().float()[:,None]/255
                b=(F.interpolate(b,(a['size'],)*2,mode='bicubic',align_corners=False).clamp(0,1).expand(-1,3,-1,-1)-mu)/sd
                o.append((m(b).float().softmax(1)+m(b.flip(3)).float().softmax(1))/2)
        r[s].append(torch.cat(o).cpu().numpy())
    r[s]=np.stack(r[s])
np.savez(out,**r)
