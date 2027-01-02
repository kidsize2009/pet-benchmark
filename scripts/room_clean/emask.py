"""Dog mask for clips whose room IS the plate: what differs from the plate is him, minus his shadow, minus the light crumbs of the old cut-out."""
from comp import *
K=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
def keepmain(b,gap=25,least=35):
    """the largest piece and everything that lies next to it (a tail cut off by crumbs of the old edge), tied to it"""
    n,l,s,_=cv2.connectedComponentsWithStats(b)
    if n<2: return b
    i=1+s[1:,4].argmax(); m=(l==i).astype(np.uint8); near=cv2.dilate(m,K(gap)); o=m.copy()
    for j in range(1,n):
        if j!=i and s[j,4]>=least and near[l==j].any(): o[l==j]=1
    if o.sum()>m.sum():
        for g in range(7,gap+5,4):                # the narrowest bridge that ties it to him
            c=o|(cv2.morphologyEx(o,cv2.MORPH_CLOSE,K(g))&cv2.dilate(o&(1-m),K(g)))
            if cv2.connectedComponents(c)[0]<=2: break
        o=c
    return o
def raw(f,P,y,sam=None,th=20,only=None,near_sam=0):
    """f,P float RGB; returns binary 1x"""
    if only is not None:          # brown fur on a brown rug: the tracker decides, only black fur is added to it
        fs=G(f,.6); lf,lp=luma(fs),luma(P); b=(sam>.5).astype(np.uint8); d=((lf<95)&(fs[...,0]-fs[...,2]<20)&(np.abs(fs-P).max(2)>24)&(lp-lf>12)).astype(np.uint8); d|=((lp-lf>85)&(fs[...,0]-fs[...,2]<52)&(lf<105)&(np.arange(len(lf))[:,None]<y+4)).astype(np.uint8); d=cv2.morphologyEx(d,cv2.MORPH_OPEN,K(3)); tan=((np.abs(fs-P).max(2)>30)&(fs[...,0]-fs[...,2]>78)&(fs[...,0]-fs[...,1]>42)&(cv2.dilate(b,K(13))>0)&(np.arange(len(lf))[:,None]>y-10)).astype(np.uint8); d|=cv2.morphologyEx(tan,cv2.MORPH_OPEN,K(3)); b=keepmain(cv2.morphologyEx(b|d,cv2.MORPH_CLOSE,K(7)))
        n,l,s,_=cv2.connectedComponentsWithStats(1-b,connectivity=4)
        for i in range(1,n):
            if s[i,4]<90: b[l==i]=1
        return b
    fs=G(f,.6); lf,lp=luma(fs),luma(P); d=np.abs(fs-P).max(2); h,w=lf.shape; cand=d>th
    r=(fs+4)/(P+4); k=r.mean(2); spread=r.max(2)-r.min(2); Y=np.arange(h)[:,None]
    shd=(spread<.2)&(k>.40)&(k<1.02)&(lf>34)&(Y>y)
    cush=(((fs[...,2]>=fs[...,0]-14)&(lf>40))|((fs[...,2]-fs[...,0]>14)&(lf>26)))&(Y>y)                # cushion (grey, blue) under him, also in the shade
    shd|=cush
    hi=cv2.dilate(lp,K(7)); lite=lf>hi+5                        # lighter than anything of the room near it
    near=cv2.erode(cand.astype(np.uint8),K(9))==0               # close to the border of the changed area
    b=cand&~shd&~(lite&near)
    b=cv2.morphologyEx(b.astype(np.uint8),cv2.MORPH_OPEN,K(3))
    if near_sam and sam is not None:      # the room was redrawn here and there: only what the tracker saw, the red toy and black fur count
        toy=((fs[...,0]>85)&(fs[...,1]<.34*fs[...,0])&(fs[...,2]<.4*fs[...,0])&(Y>y-5)).astype(np.uint8); blk=((lf<52)&(lp-lf>26)).astype(np.uint8)
        b&=cv2.dilate(cv2.morphologyEx((sam>.5).astype(np.uint8)|toy|blk,cv2.MORPH_OPEN,K(3)),K(near_sam))
    if sam is not None: b|=(sam>.5).astype(np.uint8)
    b=cv2.morphologyEx(b,cv2.MORPH_CLOSE,K(7))
    n,l,s,_=cv2.connectedComponentsWithStats(b); 
    if n<2: return b
    i=1+s[1:,4].argmax(); b=(l==i).astype(np.uint8)
    # closed gaps inside him
    n,l,s,_=cv2.connectedComponentsWithStats(1-b,connectivity=4)
    for i in range(1,n):
        x,yy,ww,hh,ar=s[i]
        if ar<120 or (ar<900 and np.median(d[l==i])>th): b[l==i]=1
    return b
def refine(f,P,b,y=9999,dk=50,gap=28):
    """the border is where a pixel is nearer to his own colour than to the room: the old light or dark rim goes to the room"""
    f=f.astype(np.float32); core=cv2.erode(b,K(7)); th=cv2.morphologyEx(b,cv2.MORPH_OPEN,K(9)); thin=b&(cv2.dilate(th,K(5))==0); core|=cv2.erode(thin,K(3))
    lf,lp=luma(G(f,.5)),luma(P); bl=G(f[...,2]-f[...,0],.7); navy=(bl>14)&(lf>24)&(np.arange(len(lf))[:,None]>y)
    dark=cv2.morphologyEx(((lf<dk)&(lp-lf>gap)&~navy).astype(np.uint8),cv2.MORPH_CLOSE,K(5))   # black fur; the dashes of the old edge inside it are closed
    n,l,s,_=cv2.connectedComponentsWithStats(dark|core); i=1+s[1:,4].argmax(); dark&=(l==i).astype(np.uint8)
    core|=cv2.erode(dark,K(3)); lit=(lf-cv2.medianBlur(np.clip(lf,0,255).astype(np.uint8),9))>10
    cf=(core>0)&~lit; cf=cf.astype(np.float32); n=G(cf,2.2); C=np.stack([G(f[...,i]*cf,2.2) for i in range(3)],-1)/np.maximum(n,1e-3)[...,None]; n2=G(cf,5); C2=np.stack([G(f[...,i]*cf,5) for i in range(3)],-1)/np.maximum(n2,1e-3)[...,None]; q=np.clip(n/.05,0,1)[...,None]; C=C*q+C2*(1-q)
    v=C-P; L=(v**2).sum(2); a=np.clip(((f-P)*v).sum(2)/np.maximum(L,1),-1,2); conf=ss(np.sqrt(L),35,70)
    a=conf*a+(1-conf)*np.where(b>0,1.,0.); o=((a>.5)&(b>0))|(core>0)|(dark>0)
    return keepmain(cv2.morphologyEx(o.astype(np.uint8),cv2.MORPH_CLOSE,K(3))),C
def rim(f,C,a,px=3):
    """last pixels inside: anything lighter than his own colour there is a crumb of the old edge"""
    d=cv2.distanceTransform((a>.5).astype(np.uint8),cv2.DIST_L2,5); w=np.clip((px+1.5-d)/1.5,0,1); ex=(f-C).max(2); big=cv2.dilate(cv2.morphologyEx((luma(f)>110).astype(np.uint8),cv2.MORPH_OPEN,K(5)),K(5)); w=w*ss(ex,8,24)*(1-np.clip(G(big.astype(np.float32),.8),0,1)); return f*(1-w[...,None])+C*w[...,None]
def smooth(b,sig=1.7,ramp=1.5,shift=0.0,S=3):
    """binary -> contour without teeth -> soft edge, all at Sx"""
    h,w=b.shape; u=cv2.resize(b.astype(np.float32),(w*S,h*S),interpolation=cv2.INTER_LINEAR); g=G(u,sig*S); m=(g>.5).astype(np.uint8)
    # thin parts (the tail and its tip) would shrink under that blur: they get a light one
    thin=b&(1-cv2.morphologyEx(b,cv2.MORPH_OPEN,K(11))); n,l,st,_=cv2.connectedComponentsWithStats(thin); keep=np.zeros_like(b)
    for i in range(1,n):
        if st[i,4]>=40: keep[l==i]=1
    if keep.any():
        z=cv2.dilate(keep,K(5)); m|=((G(u,1.0*S)>.5)&(cv2.resize(z,(w*S,h*S),interpolation=cv2.INTER_NEAREST)>0)).astype(np.uint8)
    d=cv2.distanceTransform(m,cv2.DIST_L2,5)-cv2.distanceTransform(1-m,cv2.DIST_L2,5)
    return cv2.resize(np.clip(.5+(d/S+shift)/ramp,0,1).astype(np.float32),(w,h),interpolation=cv2.INTER_AREA)

def spots(f,boxes,up=12):
    """light crumbs of the old edge that lie inside him: taken over by their surroundings"""
    f=f.copy()
    for x0,y0,x1,y1 in boxes:
        p=f[y0:y1,x0:x1]; l=luma(p); med=cv2.medianBlur(np.clip(p,0,255).astype(np.uint8),13).astype(np.float32); w=ss(l-luma(med),up*.5,up); w=np.clip(G(cv2.dilate(w,K(3)),.6),0,1)[...,None]; f[y0:y1,x0:x1]=p*(1-w)+med*w
    return f
def hull(b,boxes,k=25):
    """where his fur has the colour of the room (brow on the armchair) the outline is closed"""
    c=cv2.morphologyEx(b,cv2.MORPH_CLOSE,K(k)); o=b.copy()
    for x0,y0,x1,y1 in boxes: o[y0:y1,x0:x1]=c[y0:y1,x0:x1]
    return o
