"""Class activation maps of family F2 (three DenseNet201 networks). The networks end in global
average pooling and one dense layer, for which Grad-CAM equals ReLU(sum_c w_ck A_c) up to a constant."""
import sys,pathlib; R=pathlib.Path(__file__).resolve().parent; sys.path.insert(0,str(R/'src'))
import tensorflow as tf,numpy as np
for g in tf.config.list_physical_devices('GPU'): tf.config.experimental.set_memory_growth(g,True)
from tensorflow import keras; import train_v9
p,y=train_v9.list_split('test'); y=np.array(y); cams=0; pr=0; ck=0
for i in range(3):
    m=keras.models.load_model(R/f'results/checkpoints_v25/densenet201_299px_trainval_seed{i}.keras',compile=False,safe_mode=False,custom_objects={'preprocess_input':keras.applications.densenet.preprocess_input})
    base=[l for l in m.layers if isinstance(l,keras.Model)][0]; W,b=m.layers[-1].get_weights()
    feat=keras.Model(base.input,base.get_layer('relu').output); out=[];q=[]
    for k in range(0,len(p),64):
        x=tf.stack([train_v9._load_image(f,0)[0] for f in p[k:k+64]]); A=feat(keras.applications.densenet.preprocess_input(x),training=False).numpy()
        z=A.mean((1,2))@W+b; e=np.exp(z-z.max(1,keepdims=True)); q.append(e/e.sum(1,keepdims=True)); out.append(np.einsum('nhwc,ck->nhwk',A,W))
    out=np.concatenate(out); q=np.concatenate(q); ck=max(ck,np.abs(q[:64]-m.predict(tf.stack([train_v9._load_image(f,0)[0] for f in p[:64]]),verbose=0)).max())
    cams=cams+out/3; pr=pr+q/3
print('max difference to model output',ck,'accuracy',(pr.argmax(1)==y).mean())
pred=pr.argmax(1); cam=np.maximum(cams[np.arange(len(y)),:,:,pred],0)
np.savez(R/'cam_F2.npz',cam=cam.astype('float32'),prob=pr,y=y,path=np.array([str(pathlib.Path(f).relative_to(R.parent)) for f in p]))
