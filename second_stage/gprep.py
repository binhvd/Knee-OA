import sys,numpy as np; sys.path.insert(0,'../first_stage/src')
if sys.argv[1]=='list':
    from gornale_v28_crossdataset import list_gornale
    p,l=list_gornale(); np.savez('gornale_list.npz',p=np.array([str(q) for q in p]),l=np.array(l))
else:
    import cv2
    d=np.load('gornale_list.npz'); X=[]; n16=0
    for q in d['p']:
        a=cv2.imread(str(q),cv2.IMREAD_UNCHANGED); a=a if a.ndim==2 else a[...,:3].mean(2)
        n16+=a.max()>255; a=a.astype('float32'); a=a*255/max(a.max(),1)   # scaled to the image maximum, as in the original evaluation
        X.append(cv2.resize(a,(299,299),interpolation=cv2.INTER_AREA).round().clip(0,255).astype('uint8'))
    np.savez('gornale.npz',x=np.stack(X),y=d['l']); print(len(X),np.bincount(d['l']),'16-bit',n16)
