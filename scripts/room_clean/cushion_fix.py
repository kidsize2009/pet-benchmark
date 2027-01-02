"""Straight stripes on the front of the cushion: in three poses the picture was glued from two
renders along one row (y=1155), the lower stripes are shifted there. The lower part is moved
sideways, frame by frame, until it continues the upper stripes."""
import numpy as np,cv2
from jagfix import yb
X0,X1=60,375; BOT=1190
WC=np.array([-.3,.1,1.],np.float32)
def _nrm(v):
    g=lambda q:cv2.GaussianBlur(q[None].astype(np.float32),(0,0),12)[0]
    t=v-g(v); return t/(np.sqrt(g(t*t))+1)
def shift_curve(E,ds,xs,pen):
    n=len(xs); c=E[0].copy(); bk=np.zeros((n,len(ds)),np.int32)
    for i in range(1,n):
        t=c[None]+pen; bk[i]=t.argmin(1); c=t.min(1)+E[i]
    j=int(c.argmin()); out=np.zeros(n)
    for i in range(n-1,-1,-1): out[i]=ds[j]; j=bk[i][j]
    return cv2.GaussianBlur(np.pad(out,40,'edge')[None].astype(np.float32),(0,0),7)[0][40:-40]
def fix(V,x0,y0,YS=1155,log=None):
    """V: uint8 BGR frames of the patch whose corner is (x0,y0) in the 720x1280 room"""
    TOP=YS-8; n=len(V); a,b=X0-x0,X1-x0; r=V[:,TOP-y0:BOT-y0,a:b].astype(np.float32)
    k=YS-TOP
    L=np.median(r,axis=0)
    ds=np.arange(-9,9.01,.5); pen=(ds[:,None]-ds[None])**2*1.2; xs=np.arange(76,344); X=np.arange(X0,X1)
    bot=_nrm((L[k+2:k+6]@WC).mean(0)); E=[]
    for t in range(n):
        top=_nrm((r[t,k-7:k-3]@WC).mean(0))
        e=np.stack([(np.interp(xs,X,top)-np.interp(xs+d,X,bot))**2 for d in ds],1).astype(np.float32)
        E.append(np.minimum(e,2.0))
    E=np.array(E); K=cv2.getGaussianKernel(9,2)[:,0]; P=np.pad(E,((4,4),(0,0),(0,0)),'edge'); E=sum(K[i]*P[i:i+n] for i in range(9))
    D=[]
    for t in range(n):
        e=cv2.GaussianBlur(E[t],(1,31),sigmaX=.01,sigmaY=5)+.002*ds[None]**2
        D.append(shift_curve(e,ds,xs,pen))
    D=np.array(D); P=np.pad(D,((6,6),(0,0)),'edge'); K=cv2.getGaussianKernel(13,2.5)[:,0]; D=sum(K[i]*P[i:i+n] for i in range(13))
    amp=np.abs(D[:,20:-20]).mean(1); w=np.clip((amp-.35)/.5,0,1)
    if log: log(f'shift px: start {amp[0]:.1f} mid {amp[n//2]:.1f} end {amp[-1]:.1f}')
    yy,xx=np.mgrid[TOP:BOT,X0:X1].astype(np.float32); b0=yb(xx)
    inside=np.clip((b0-yy-.8)/2.2,0,1)*np.clip((yy-(YS-4.6))/1.6,0,1)
    inside=inside*np.clip((b0-(YS+2))/7,0,1)
    ysrc=np.maximum(yy,YS+2.0)
    out=V.copy()
    for t in range(n):
        if w[t]<=0: continue
        d=np.interp(X,xs,D[t]).astype(np.float32)[None].repeat(BOT-TOP,0)*w[t]
        S=cv2.remap(L,(xx+d-X0).astype(np.float32),(np.maximum(yb(xx+d)-(b0-ysrc),YS+1.5)-TOP).astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        df=cv2.GaussianBlur(np.abs(r[t]-L).max(2),(0,0),1.2); dog=np.clip((df-14)/14,0,1)
        dog[:k+2]=0; dog=cv2.dilate(dog,np.ones((5,5),np.uint8))
        m=(inside*(1-dog)*min(1.,3*w[t]))[...,None]; q=r[t]*(1-m)+S*m
        out[t,TOP-y0:BOT-y0,a:b]=np.clip(np.rint(q),0,255)
    return out,D,w
