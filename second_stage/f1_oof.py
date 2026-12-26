import sys,pathlib,numpy as np,glob
R=pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0,str(R/'first_stage/src'))
import tensorflow as tf
for g in tf.config.list_physical_devices('GPU'): tf.config.experimental.set_memory_growth(g,True)
from tensorflow import keras
from models import BACKBONES
import train_v9,train_v29_pooled as v29
from sklearn.model_selection import StratifiedKFold
p,l=train_v9.list_split('train'); a,b=np.array(p),np.array(l); assert len(a)==6604
k=int(sys.argv[1]); tr,va=list(StratifiedKFold(5,shuffle=True,random_state=42).split(a,b))[k]
ck=[c for c in glob.glob(str(R/'first_stage/results/checkpoints*/*')) if 'v24' in c and f'fold{k}' in c]; print(ck); assert len(ck)==1
m=keras.models.load_model(ck[0],compile=False,safe_mode=False,custom_objects={'preprocess_input':BACKBONES['densenet201'][1]})
q=v29.predict_tta(m,a[va].tolist()); np.savez(R/f'second_stage/oof_f1_{k}.npz',p=q,y=b[va],id=np.array([pathlib.Path(x).name for x in a[va]])); print('acc',k,(q.argmax(1)==b[va]).mean())
