"""Train one ensemble member with the original project code and save its
per-image probabilities. usage: run_member.py FAMILY INDEX
Note: data/.../train holds the original train+val images merged; val is empty."""
import sys, pathlib, json, time
R=pathlib.Path(__file__).resolve().parent; sys.path.insert(0,str(R/'src'))
import tensorflow as tf
for g in tf.config.list_physical_devices('GPU'): tf.config.experimental.set_memory_growth(g,True)
import numpy as np
from tensorflow import keras
# Keras 3.16 disables Dropout after a backbone called with training=False; refuse to run there
_i=keras.Input((4,)); _b=keras.Model(_i,keras.layers.Dense(500,kernel_initializer='ones')(_i))
_m=keras.Model(_i,keras.layers.Dropout(0.4)(_b(_i,training=False)))
_d=float((np.asarray(_m(np.ones((8,4),'float32'),training=True))==0).mean()); print('dropout check',keras.__version__,round(_d,3),flush=True)
assert 0.3<_d<0.5,'dropout inactive'
from train_v2 import metrics_from_probs
import train_v9
fam,i=sys.argv[1],int(sys.argv[2]); t0=time.time()
P=R/'probs'; P.mkdir(exist_ok=True); out=P/f'{fam}_{i}.npz'
if out.exists(): sys.exit('exists')
p,l=train_v9.list_split('train'); pv,lv=train_v9.list_split('val'); p+=pv; l+=lv
assert len(p)==6604,len(p)
if fam=='F1':
    import train_v24_cv as m; from sklearn.model_selection import StratifiedKFold
    a,b=np.array(p),np.array(l)
    tr,va=list(StratifiedKFold(5,shuffle=True,random_state=42).split(a,b))[i]
    ck,_=m.train_fold(i,a[tr].tolist(),b[tr].tolist(),a[va].tolist(),b[va].tolist())
elif fam=='F2':
    import train_v25_trainval as m; ck,_=m.train_one(i,p,l)
elif fam=='F3':
    import train_v29_pooled as m; ck,_,_=m.train_one(i,'oai_only_nocw',p,l,[0]*len(p))
elif fam=='F3fix':  # as F3, but the dataset repeats, so that every epoch is complete
    import train_v29_pooled as m; o=m.make_dataset
    m.make_dataset=lambda *x,**k:(o(*x,**k).repeat() if k.get('augment') else o(*x,**k))
    m.CKPT_DIR=R/'results'/'checkpoints_F3fix'; m.CKPT_DIR.mkdir(exist_ok=True)
    ck,_,_=m.train_one(i,'oai_only_nocw',p,l,[0]*len(p)); m.make_dataset=o
elif fam in('F4','F4fix'):  # two heads, OAI + 80% of Gornale
    import train_v29_pooled as m, train_v30_bothdatasets as v30
    if fam=='F4fix':
        o=m.make_dataset
        m.make_dataset=lambda *x,**k:(o(*x,**k).repeat() if k.get('augment') else o(*x,**k))
    m.CKPT_DIR=R/'results'/f'checkpoints_{fam}'; m.CKPT_DIR.mkdir(exist_ok=True)
    gp,gl,gtp,gtl=v30.gornale_split(); print('gornale',len(gp),len(gtp))
    ck,_,_=m.train_one(i,'pooled_2head',p+gp,l+gl,[0]*len(p)+[1]*len(gp))
elif fam=='F7':
    import train_v35_seqtransfer as m
    g=m.pretrain_on_gornale(i); ck,_=m.finetune_on_oai(i,g,p,l)
elif fam in('F5','F6'):
    import train_v33_arch_diversity as m; arch={'F5':'convnexttiny','F6':'efficientnetb3'}[fam]; ck,_=m.train_one(arch,i,p,l)
keras.backend.clear_session()
from models import BACKBONES
arch={'F5':'convnexttiny','F6':'efficientnetb3'}.get(fam,'densenet201')
model=keras.models.load_model(ck,compile=False,safe_mode=False,custom_objects={'preprocess_input':BACKBONES[arch][1]})
import train_v29_pooled as v29
res={}
for s in('test','auto_test'):
    q,y=train_v9.list_split(s)
    res[s]=v29.predict_tta(model,q,True) if fam in('F4','F4fix') else v29.predict_tta(model,q) if fam in('F1','F2','F3','F3fix') else train_v9.predict_tta(model,q)
    res[s+'_y']=np.array(y); res[s+'_id']=np.array([pathlib.Path(x).name for x in q])
    print('RESULT',fam,i,s,json.dumps(metrics_from_probs(y,res[s])),flush=True)
if fam in('F4','F4fix'):
    res['gor']=v30.predict_head(model,gtp,'gor'); res['gor_y']=np.array(gtl)
    print('RESULT',fam,i,'gornale',json.dumps(metrics_from_probs(gtl,res['gor'])),flush=True)
np.savez(out,**res); print('DONE',fam,i,round(time.time()-t0),'s',flush=True)
