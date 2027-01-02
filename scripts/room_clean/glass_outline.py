"""Dog in front of the window panes: matte with one smooth outline for the weather outside (POCC tracks of the light kit).

glass_matte.py followed every codec block of the sunlit chin and the collar; this one takes the tracker (sam.py) for the
shape, the plate for the border, and smooths the contour at 3x. Kept as run in the cloud: change the paths before a new run.
    python3 glass_outline.py MK-S-41 MK-S-54 MK-H-03 ...     writes textures/occlusion/<id>.occ and light_kit.json
Masks: build/glass/<id>_m.npz, made by sam.py from a crop (0,540,300,1100; the armchair clip 0,720,460,1040)."""
import sys; sys.path.insert(0,'/home/claude/ph'); sys.path.insert(0,'/home/claude/pb')
from emask import *; from wsill import day,pl
import os,json; from lib import R
GB=(25,385,182,897); PAD=24; X0,Y0,X1,Y1=0,361,GB[2]+PAD,GB[3]+PAD
PL=pl[Y0:Y1,X0:X1,::-1].astype(np.float32)
def sam(k,n):
    p=f'build/glass/{k}_m.npz'
    if not os.path.exists(p): return None
    m=np.load(p)['M']; ox,oy=(0,540) if k!='MK-S-19' else (0,720); h,w=m.shape[1]//2,m.shape[2]//2; o=np.zeros((n,1280,720),np.uint8)
    for t in range(n): o[t,oy:oy+h,ox:ox+w]=cv2.resize(m[t],(w,h),interpolation=cv2.INTER_AREA)
    return o[:,Y0:Y1,X0:X1]
def core(f,s):
    """f float RGB of the crop. Dog = not the plate, near what the tracker saw"""
    fs=G(f,.6); d=np.abs(fs-PL).max(2); b=(d>26).astype(np.uint8)
    if s is not None: sm=(s>127).astype(np.uint8); b=(b&cv2.dilate(sm,K(5)))|cv2.erode(sm,K(3)); free=cv2.erode((s<60).astype(np.uint8),K(3))
    b=cv2.morphologyEx(b,cv2.MORPH_OPEN,K(3)); b=cv2.morphologyEx(b,cv2.MORPH_CLOSE,K(5))
    if s is not None: b&=1-free
    n,l,st,_=cv2.connectedComponentsWithStats(b); o=np.zeros_like(b)
    for i in range(1,n):
        if st[i,4]>=60: o[l==i]=1
    n,l,st,_=cv2.connectedComponentsWithStats(1-o,connectivity=4)
    for i in range(1,n):
        if st[i,4]<=160 and not (s is not None and np.median(s[l==i])<60): o[l==i]=1
    return o
def border(f,b):
    """the border is where a pixel is nearer to his own colour just inside than to the plate"""
    c=cv2.erode(b,K(9)); th=cv2.morphologyEx(b,cv2.MORPH_OPEN,K(11)); thin=b&(cv2.dilate(th,K(5))==0); c|=cv2.erode(thin,K(3)); cf=c.astype(np.float32)
    C=np.zeros_like(f); W_=np.zeros(b.shape,np.float32)
    for s in(1.8,3.5,7):
        n=G(cf,s); Q=np.stack([G(f[...,i]*cf,s) for i in range(3)],-1)/np.maximum(n,1e-4)[...,None]; w=np.clip(n/.06,0,1)*(1-W_); C+=Q*w[...,None]; W_+=w
    C/=np.maximum(W_,1e-3)[...,None]; v=C-PL; L=(v**2).sum(2); a=np.clip(((f-PL)*v).sum(2)/np.maximum(L,1),-1,2); conf=ss(np.sqrt(L),30,60); a=conf*a+(1-conf)*b
    o=((a>.55)&(b>0))|(c>0); o=cv2.morphologyEx(o.astype(np.uint8),cv2.MORPH_CLOSE,K(5))
    fs=G(f,.6); pale=((fs.min(2)>118)&(fs.max(2)-fs.min(2)<85)&(np.arange(Y0,Y1)[:,None]>768)&(np.arange(Y0,Y1)[:,None]<806)).astype(np.uint8); pale=cv2.morphologyEx(pale,cv2.MORPH_OPEN,K(5))      # the pale wedge of window between ear and collar; studs are smaller, his nose is higher
    w=(pale|(1-o)).astype(np.uint8); n,l,_,_=cv2.connectedComponentsWithStats(w,connectivity=4); out=np.zeros(n,bool); out[np.unique(l[(o==0)])]=True; out[0]=False
    o[out[l]]=0; return cv2.morphologyEx(o,cv2.MORPH_OPEN,K(3))
def build(k,ts=None,F=None):
    F=day(k) if F is None else F; S=sam(k,len(F)); R=[]
    for t in ts if ts is not None else range(len(F)):
        f=F[t,Y0:Y1,X0:X1,::-1].astype(np.float32); q=core(f,None if S is None else S[t])
        if k=='MK-S-19':         # the armchair stands a few pixels wider in this clip and the tracker took its edge for him
            fs=G(f,1.); o=(fs[...,0]-fs[...,2]>62)&(np.arange(Y0,Y1)[:,None]<832); q[cv2.dilate(o.astype(np.uint8),K(3))>0]=0; q=cv2.morphologyEx(q,cv2.MORPH_OPEN,K(9))
        R.append(border(f,q))
    return np.array(R),F
def soft(b,sig=1.5): return smooth(b,sig,1.6,-.5)
def steady(B):
    """a speck that lives one frame is not his outline; a fast ear is"""
    Q=np.pad(B,((1,1),(0,0),(0,0)),'edge').astype(np.int8); J=((Q[:-2]+Q[1:-1]+Q[2:])>=2).astype(np.uint8); O=B.copy()
    for t in range(len(B)):
        for d,val,lim in((B[t]&(1-J[t]),0,30),(J[t]&(1-B[t]),1,40)):
            n,l,s,_=cv2.connectedComponentsWithStats(d); small=np.flatnonzero(s[:,4]<lim); O[t][np.isin(l,small[small>0])]=val
    return O
def track(k):
    B,_=build(k); B=steady(B); A=(slice(GB[1]-Y0,GB[3]-Y0),slice(GB[0]-X0,GB[2]-X0)); return np.stack([np.rint(soft(b)[A]*15).astype(np.uint8)*17 for b in B])
def write(ks):
    from scripts.light_kit import glass_matte as GM
    L=R+'mikkibase/src/main/assets/packs/mikki_room_v2/light/'; p=L+'light_kit.json'; raw=open(p,encoding='utf-8',newline='').read(); J=json.loads(raw)
    for k in ks:
        m=track(k); d=GM.encode(m); assert (GM.decode(d)==m).all(); open(L+f'textures/occlusion/{k}.occ','wb').write(d); J['glass']['occlusion_tracks'][k]=GM.track_meta(k,m,len(d)); print(k,m.shape,len(d),J['glass']['occlusion_tracks'][k]['area_max'],flush=True)
    s=json.dumps(J,ensure_ascii=False,indent=1); s=s.replace('\n','\r\n') if '\r\n' in raw else s; s+=('\n' if raw.endswith('\n') else ''); open(p,'w',encoding='utf-8',newline='').write(s)
if __name__=='__main__': write(sys.argv[1:])
