import numpy as np,cv2
def ss(x,a,b):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
G=lambda im,s:cv2.GaussianBlur(im,(0,0),s)
LW=np.array([.299,.587,.114],np.float32)
def luma(a): return a@LW
def dogalpha(M,w,h,grow=1.0):
    """2x binary mask -> soft 1x alpha, grown by `grow` px"""
    m=(M>0).astype(np.uint8)*255
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    n,l,st,_=cv2.connectedComponentsWithStats(m)
    if n>1:
        for i in range(1,n):
            if st[i,4]<400: m[l==i]=0
    f=G(m.astype(np.float32)/255,2.2)          # ~1.1 px at 1x
    # shift the 0.5 contour outwards
    d=cv2.distanceTransform((m==0).astype(np.uint8),cv2.DIST_L2,5)-cv2.distanceTransform((m>0).astype(np.uint8),cv2.DIST_L2,5)
    a=np.clip(0.5-(d-2*grow)/3.0,0,1)
    return cv2.resize(a.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA)
def level(F,P,dog):
    room=(G(dog,6)<.02)&(np.abs(F-P).max(2)<22)
    return F+(P-F)[room].mean(0) if room.sum()>2000 else F
def shadow(F,P,dog,zone,lo=6,hi=14,reach=60,soft=1.0):
    dk=G(luma(P)-luma(F),1.5)*zone*(dog<.5)
    w=ss(dk,lo,hi)
    # only shadows that touch him
    b=((w>.3)|(dog>.3)).astype(np.uint8); b=cv2.morphologyEx(b,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    n,l=cv2.connectedComponents(b); keep=np.unique(l[dog>.6]); keep=keep[keep>0]
    near=np.isin(l,keep).astype(np.float32)
    near=np.clip(G(cv2.dilate(near,np.ones((7,7),np.uint8)),2.5),0,1)
    w=np.clip(G(cv2.dilate(w,np.ones((5,5),np.uint8)),2),0,1)*near
    return w
def comp(F,P,dog,zone,static=None,**k):
    """dog + his shadow from the clip, everything else from the clean room"""
    F=level(F,P,dog); w=shadow(F,P,dog,zone,**k)
    a=np.maximum(dog,w)
    if static is not None: a=np.maximum(a,static)
    return F*a[...,None]+P*(1-a[...,None]),a,F

def fillgaps(M,r=2):
    """a part that the tracker drops for a frame or two comes back: now OR (just before AND just after)"""
    B=np.asarray(M)>127; n=len(B); O=B.copy()
    for t in range(n):
        p=np.zeros_like(B[0]); q=p.copy()
        for i in range(1,r+1):
            if t-i>=0: p|=B[t-i]
            if t+i<n: q|=B[t+i]
        O[t]|=p&q
    return (O*255).astype(np.uint8)
def tsmooth(W,s=1.2):
    W=np.asarray(W,np.float32); n=len(W); r=int(3*s); k=cv2.getGaussianKernel(2*r+1,s)[:,0]; P=np.pad(W,((r,r),(0,0),(0,0)),'edge'); O=np.zeros_like(W)
    for i in range(2*r+1): O+=k[i]*P[i:i+n]
    return O

def fillholes(a,maxarea=2500):
    """small closed gaps between his paws (the name tag, the chest) belong to him"""
    b=(a>.35).astype(np.uint8); n,l,st,_=cv2.connectedComponentsWithStats(1-b,connectivity=4); H,W=b.shape; o=np.zeros_like(b)
    for i in range(1,n):
        x,y,w,h,ar=st[i]
        if ar<=maxarea and x>0 and y>0 and x+w<W and y+h<H: o[l==i]=1
    return np.maximum(a,np.clip(G(cv2.dilate(o,np.ones((3,3),np.uint8)).astype(np.float32),1.0)*1.4,0,1)) if o.any() else a
