"""Clips where the armchair and the plaid behind the dog were redrawn: the plate comes back everywhere behind him."""
from edge2 import *
TOY={'MK-H-05'}
def mask(k):
    F=np.load(f'build/edge/{k}.npz')['F']; M_=np.load(f'build/edge/{k}_m.npz')['M']; h,w=F.shape[1:3]; out=[]; bx=INF[k]['box']; PL=plate('night' if k in('MK-S-35','MK-S-36') else 'day')[bx[1]:bx[3],bx[0]:bx[2],::-1].astype(np.float32); P0=luma(PL)
    for f,m in zip(F,fillgaps(M_,2)):
        s=cv2.resize((m>0).astype(np.float32),(w,h),interpolation=cv2.INTER_AREA); f=f.astype(np.float32); fs=G(f,.6); l=luma(fs); fur=((l<105)&(fs[...,0]-fs[...,2]<34)).astype(np.uint8); b=cv2.morphologyEx((s>.4).astype(np.uint8)|fur,cv2.MORPH_CLOSE,K(7))
        red=(f[...,0]>120)&(f[...,1]<75)&(f[...,0]-f[...,1]>85)&(f[...,1]-f[...,2]<22); toy=k in TOY and red.sum()>120
        if toy: b|=red.astype(np.uint8)
        n,lb,st,_=cv2.connectedComponentsWithStats(b); i=1+st[1:,4].argmax(); keep=(lb==i).astype(np.uint8)
        for _ in range(3 if toy else 1):
            near=cv2.dilate(keep,K(25 if toy else 9))
            for j in range(1,n):
                if j!=i and st[j,4]>(60 if toy else 25) and near[lb==j].any(): keep[lb==j]=1
        if toy: c=cv2.morphologyEx(keep,cv2.MORPH_CLOSE,K(41)); c[190:]=0; keep|=c
        soft=((l<128)&(fs[...,0]-fs[...,2]<56)&(P0-l>22)).astype(np.uint8)         # blurred tip of the tail, motion blur of an ear
        for _ in range(6): keep|=cv2.dilate(keep,K(3))&soft
        sp=((f.min(2)>128)&(f.max(2)-f.min(2)<60)&(np.abs(f-PL).max(2)>34)).astype(np.uint8); keep|=cv2.dilate(sp,K(3))&cv2.dilate(keep,K(13))&((f.min(2)>95)&(np.abs(f-PL).max(2)>24)).astype(np.uint8)
        n,lb,st,_=cv2.connectedComponentsWithStats(1-keep,connectivity=4)
        for j in range(1,n):
            if st[j,4]<700: keep[lb==j]=1
        out.append(keep)
    return F,np.array(out)
def zone(k,P):
    """where the plate may come back: above the cushion and the floor shadow (armchair, plaid, wall)"""
    h,w=P.shape[:2]; y=np.arange(h,dtype=np.float32)[:,None]; return np.repeat(1-np.clip((y-205)/14,0,1),w,1)
def run(k,view=None):
    F,B=mask(k); x0,y0,x1,y1=INF[k]['box']; n=len(F); A=np.array([smooth(b,1.4,2.2,1.1) for b in B]); A,R=ends(k,A);
    for fl in INF[k]['files'] if view is None else [f for f in INF[k]['files'] if '__' not in f]:
        b=[bb for kk,(bb,cc) in M.items() if cc['file']==fl][0]; c=[cc for kk,(bb,cc) in M.items() if cc['file']==fl][0]; v=dec(b+fl); rx0,ry0,rx1,ry1=c['patch']['rect'] if 'patch' in c else (0,0,720,1280); pf=plate('morning' if '__morning' in fl else 'evening' if '__evening' in fl else 'day'); P=pf[y0:y1,x0:x1,::-1].astype(np.float32); Zn=zone(k,P); full=np.repeat(pf[None],n,0); full[:,ry0:ry1,rx0:rx1]=v
        out=full.copy()
        for t in range(n):
            f=full[t,y0:y1,x0:x1,::-1].astype(np.float32); d=np.abs(G(f,1.2)-G(P,1.2)).max(2); a=A[t]; q=d*(cv2.dilate(a,K(5))<.05); w=R[t]*(1-a)*Zn*ss(G(cv2.dilate(q,K(9)),5),7,14)
            # the border of the box stays as it was
            e=np.ones_like(w); e[:, :12]*=np.linspace(0,1,12)[None]; e[:, -12:]*=np.linspace(1,0,12)[None]; w=w*e
            out[t,y0:y1,x0:x1]=np.clip(np.rint(f*(1-w[...,None])+P*w[...,None]),0,255).astype(np.uint8)[...,::-1]
        if view is not None: return full[:,y0:y1,x0:x1],out[:,y0:y1,x0:x1]
        os.makedirs('build/edge/out',exist_ok=True); q='build/edge/out/'+os.path.basename(fl); enc(out[:,ry0:ry1,rx0:rx1],q,20); print(fl,os.path.getsize(b+fl)//1024,'->',os.path.getsize(q)//1024,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='view':
        a,b=run(sys.argv[2],1); cv2.imwrite('/home/claude/ph/ev.jpg',np.vstack([np.hstack([cv2.resize(q[int(t)],None,fx=2.2,fy=2.2,interpolation=cv2.INTER_CUBIC) for q in(a,b)]) for t in sys.argv[3].split(',')]),[1,90])
    else:
        for k in sys.argv[1:]: run(k)
