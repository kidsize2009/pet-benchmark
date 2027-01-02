"""MK-G-08: the model let a patch of sun crawl over the floor on the left of the cushion (frames 20-84); the floor there is the room picture"""
import sys; import room,numpy as np,cv2,os
from comp import ss
OLD='/home/claude/ph/old3/'; _enc,_dec=room.enc,room.dec
X=np.arange(720,dtype=np.float32)[None]; Y=np.arange(1280,dtype=np.float32)[:,None]
e=((X-217)/163)**2+((Y-1116)/74)**2; F=(1-ss(X,78,104))*ss(Y,1062,1082)*(1-ss(Y,1215,1250))*ss(e,1.10,1.24)
def dec(p): return _dec(OLD+os.path.basename(p))
def enc(v,q,crf):
    f=os.path.basename(q); ph='morning' if '__morning' in f else 'evening' if '__evening' in f else 'day'; P=room.plate(ph).astype(np.float32); y0=1280-v.shape[1]; n=len(v)
    for t in range(n):
        r=float(ss(np.float32(min(t,n-1-t)),0,12)); w=(F[y0:]*r)[:,:110,None]; v[t][:,:110]=np.clip(np.rint(v[t][:,:110]*(1-w)+P[y0:,:110]*w),0,255).astype(np.uint8)
    _enc(v,q,crf)
room.dec,room.enc=dec,enc
k='MK-G-08'; A=np.load(room.D+k+'_A.npz')['A'].astype(np.float32)/255; room.save(k,A)
