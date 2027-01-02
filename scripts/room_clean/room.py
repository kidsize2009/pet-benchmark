"""The room behind the dog was redrawn by the video model: outside him the still picture of the room comes back (armchair, plaid, wall, floor).
The cushion stays from the clip (it bends under him), except while he is away from it (episodes). python3 room.py view <id> t,t,.. | python3 room.py <id..>"""
from edge2 import *
D='build/room/'; I=json.load(open(D+'info.json')); YL=1025
TOY={'MK-R-02','MK-R-03','MK-R-04'}
def cush_top(box):
    """height of the cushion's upper border for every column of the room picture (a fixed shape)"""
    X=np.arange(720,dtype=np.float32); cx,cy,a,b=217,1112,157,64; u=np.clip(1-((X-cx)/a)**2,0,None); t=np.where(u>0,cy-b*np.sqrt(u),1112); return t
def zone(k,h,w):
    x0,y0,x1,y1=I[k]['box']; xs=np.arange(x0,x1,dtype=np.float32)[None]; night=1-np.clip((xs-238)/12,0,1) if I[k]['phase']=='night' else 1.0;   # at night only the left arm of the chair was redrawn
    t=cush_top(None)[x0:x1][None]-7; y=np.arange(y0,y1,dtype=np.float32)[:,None]; return (1-np.clip((y-(t-8))/8,0,1))*night
def wide(k): return I[k]['box'][2]-I[k]['box'][0]>600
AWAY={'MK-E-04_t2':(21,26,203,208),'MK-E-05_t1':(41,46,198,203),'MK-E-05_t2':(24,29,181,186),'MK-E-06_t1':(34,39,250,255),'MK-E-06_t2':(52,57,243,248),'MK-R-04':(26,31,9998,9999),'MK-R-02':(-9,-4,80,86)}   # he leaves the cushion / comes back
def zwide(k,Zn,a,t):
    """episodes: the left part (window, armchair, plaid, floor behind the cushion) always, the cushion while he is away from it; the right part was not redrawn and stays"""
    x0,y0,x1,y1=I[k]['box']; y,x=np.mgrid[y0:y1,x0:x1].astype(np.float32); Z=Zn*(1-np.clip((x-350)/25,0,1))
    e=((x-217)/163)**2+((y-1116)/74)**2; q=AWAY[k]; c=min(np.clip((t-q[0])/(q[1]-q[0]),0,1),np.clip((q[3]-t)/(q[3]-q[2]),0,1)); return np.maximum(Z,c*(1-ss(e,.96,1.1)))
def half(k,h,w):
    p=D+f'{k}_h.npz'
    if k=='MK-R-02': return half('MK-R-02x',h,w)[::-1]
    if not os.path.exists(p):
        M_=np.load(D+f'{k}_m.npz')['M']; H=np.array([cv2.resize(m,(w,h),interpolation=cv2.INTER_AREA) for m in M_]); del M_; O=H.copy(); n=len(H)
        for t in range(n if I[k]['phase']=='night' else 0):
            a=np.maximum(H[t-1] if t else 0,H[t-2] if t>1 else 0); b=np.maximum(H[t+1] if t+1<n else 0,H[t+2] if t+2<n else 0); O[t]=np.maximum(O[t],np.minimum(a,b))
        np.savez_compressed(p,H=O)
    return np.load(p)['H']
def mask(k,ts=None):
    F=np.load(D+f'{k}.npz')['F']; h,w=F.shape[1:3]; M_=half(k,h,w); x0,y0,x1,y1=I[k]['box']; ni=I[k]['phase']=='night'; PL=plate(I[k]['phase'])[y0:y1,x0:x1,::-1].astype(np.float32); P0=luma(G(PL,.6)); out=[]
    ts=range(len(F)) if ts is None else ts; OWNBG=None; SEEN=None
    if wide(k): q=AWAY[k]; OWNBG=np.median(F[np.linspace(max(0,q[1]+4),min(len(F)-1,q[2]-4),25).astype(int)],0).astype(np.float32); OWNBG=G(OWNBG,.8)
    if OWNBG is None and not ni:       # his own room: what stands still in the clip wherever he is not
        i=np.unique(np.linspace(0,len(F)-1,64).astype(int)); V=F[i].astype(np.float32); Q=np.array([cv2.dilate((M_[j]>40).astype(np.uint8),K(25)) for j in i])>0; V[Q]=np.nan
        import warnings; warnings.simplefilter('ignore'); OWNBG=np.nanmedian(V,0); SEEN=~np.isnan(OWNBG[...,0]); OWNBG=np.where(np.isnan(OWNBG),PL,OWNBG).astype(np.float32); OWNBG=G(OWNBG,.8); del V,Q
    for t in ts:
        f=F[t].astype(np.float32); s=M_[t].astype(np.float32)/255; fs=G(f,.6); l=luma(fs); Y=np.arange(y0,y1)[:,None]
        if ni: fur=(l<26)&(P0-l>14)&(Y<YL+20)
        else: fur=(l<105)&(fs[...,0]-fs[...,2]<34)&(P0-l>20)&(Y<YL+20)
        if not ni: fur|=(l<78)&(np.abs(fs[...,0]-fs[...,2])<26)&(P0-l>14)&(Y>=YL-5)&(Y<1150)      # the root of the tail in front of the cushion
        own=None
        if wide(k) and AWAY[k][0]-3<=t<=AWAY[k][3]+2:      # while he is away his own room does not change: everything that differs from it is him, minus a soft shadow
            fb=G(f,.8); dd=np.abs(fb-OWNBG).max(2); rr=(fb+6)/(OWNBG+6); kk=rr.mean(2); sh=(rr.max(2)-rr.min(2)<.16)&(kk>.55)&(kk<1.1); own=cv2.morphologyEx(((dd>20)&~sh&(np.arange(w)[None]<420)).astype(np.uint8),cv2.MORPH_OPEN,K(3))
        b=(s>.4).astype(np.uint8); near=cv2.dilate(b,K(5 if ni else 121)); b|=cv2.morphologyEx(fur.astype(np.uint8),cv2.MORPH_OPEN,K(3))&near; b=cv2.morphologyEx(b,cv2.MORPH_CLOSE,K(7))
        if own is None and OWNBG is not None:                                       # on the cushion: what is neither the room picture nor his own room
            fb=G(f,.8); z=np.ones((h,w),bool); X=np.arange(x0,x1)[None]; SIDE=(X<148)|(X>345); TH=np.where(SIDE,13,24)      # beside the armchair the clip's room is the plate: even a blurred tail shows
            for q_ in(OWNBG,G(PL,.8)): rr=(fb+6)/(q_+6); kk=rr.mean(2); z&=(np.abs(fb-q_).max(2)>TH)&~((~SIDE&(not ni))&(rr.max(2)-rr.min(2)<.16)&(kk>.55)&(kk<1.1))
            if SEEN is not None: z&=SEEN|SIDE        # right beside him, where the room was never seen without him, only the tracker decides
            own=cv2.morphologyEx((z&((np.arange(w)[None]<420) if wide(k) else True)&(Y<YL+15)).astype(np.uint8),cv2.MORPH_OPEN,K(3))
        if own is not None: b|=own
        if k in TOY: b|=cv2.morphologyEx(((f[...,0]>120)&(f[...,1]<75)&(f[...,0]-f[...,1]>85)&(f[...,1]-f[...,2]<22)).astype(np.uint8),cv2.MORPH_OPEN,K(3))
        n,lb,st,_=cv2.connectedComponentsWithStats(b); 
        if n<2 or s.sum()<60: out.append(np.zeros((h,w),np.uint8)); continue
        i=1+st[1:,4].argmax(); keep=(lb==i).astype(np.uint8)
        for _ in range(2):
            nr=cv2.dilate(keep,K(15))
            for j in range(1,n):
                if j!=i and st[j,4]>25 and nr[lb==j].any(): keep[lb==j]=1
        if own is not None:
            n,lb,st,_=cv2.connectedComponentsWithStats(own); nr=cv2.dilate(keep,K(41))
            for j in range(1,n):
                if st[j,4]>40 and nr[lb==j].any(): keep[lb==j]=1
        soft=((P0-l>(9 if ni else 20))&((l<40) if ni else (l<128)&(fs[...,0]-fs[...,2]<56))).astype(np.uint8)
        for _ in range(0 if ni else 5): keep|=cv2.dilate(keep,K(3))&soft
        hi,dd,lo=(70,18,52) if ni else (128,34,95)
        sp=((f.min(2)>hi)&(f.max(2)-f.min(2)<60)&(np.abs(f-PL).max(2)>dd)).astype(np.uint8); keep|=cv2.dilate(sp,K(3))&cv2.dilate(keep,K(13))&((f.min(2)>lo)&(np.abs(f-PL).max(2)>dd*.7)).astype(np.uint8)
        n,lb,st,_=cv2.connectedComponentsWithStats(1-keep,connectivity=4)
        for j in range(1,n):
            if st[j,4]<250: keep[lb==j]=1
        if ni:                       # crumbs of the old armchair that stick to the outline of the head
            o_=cv2.morphologyEx(np.pad(keep,20,'edge'),cv2.MORPH_OPEN,K(15))[20:-20,20:-20]; c_=max(0,262-x0); keep[:,:c_]=o_[:,:c_]
        out.append(keep)
    return F,np.array(out)
def room(f,P,a,Zn): return np.clip(np.rint(f*(1-(Zn*(1-a))[...,None])+P*(Zn*(1-a))[...,None]),0,255).astype(np.uint8)
GAM=(np.power(np.arange(256)/255.,.55)*255).astype(np.uint8)
def view(k,ts,s=1.5,crop=None):
    F,B=mask(k,ts); x0,y0,x1,y1=I[k]['box']; P=plate(I[k]['phase'])[y0:y1,x0:x1,::-1].astype(np.float32); Zn=zone(k,*B.shape[1:]); r=[]
    for i,t in enumerate(ts):
        a=smooth(B[i],1.2,2.2,1.1) if B[i].any() else B[i].astype(np.float32); Z0=Zn; Zn=zwide(k,Z0,a,t) if wide(k) else Z0; o=room(F[t].astype(np.float32),P,a,Zn); q=[F[t],o,np.clip(F[t]*.5+np.array([255,0,255])*.5*(1-np.maximum(a,1-Zn))[...,None]+F[t]*.5*np.maximum(a,1-Zn)[...,None],0,255).astype(np.uint8)]
        Zn=Z0
        if I[k]['phase']=='night': q=[GAM[z] for z in q]
        q=[z[...,::-1] for z in q]
        if crop: q=[z[crop[1]:crop[3],crop[0]:crop[2]] for z in q]
        z=cv2.resize(np.hstack(q),None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC); cv2.putText(z,f'{k} {t}',(5,16),0,.5,(0,255,255),1); r.append(z)
    cv2.imwrite('/home/claude/ph/ev.jpg',np.vstack(r),[1,90])
WIN={'MK-S-12':(74,82)}      # the plate comes in between these frames: before them the room is right and the tail stands on the armchair
def major(B):
    Q=np.pad(B,((1,1),(0,0),(0,0)),'edge').astype(np.int8); J=((Q[:-2]+Q[1:-1]+Q[2:])>=2).astype(np.uint8); O=B.copy()
    for t in range(len(B)):
        for d,val,lim in((B[t]&(1-J[t]),0,40),(J[t]&(1-B[t]),1,120)):
            n,l,s,_=cv2.connectedComponentsWithStats(d); small=np.flatnonzero(s[:,4]<lim); O[t][np.isin(l,small[small>0])]=val
    return O
def run(k,src=None):
    F,B=mask(k); B=major(B); x0,y0,x1,y1=I[k]['box']; n=len(B); A=np.array([smooth(b,1.2,2.2,1.1) if b.any() else b.astype(np.float32) for b in B]); np.savez_compressed(D+k+'_A.npz',A=(A*255).astype(np.uint8)); del F,B; save(k,A)
    if k in('MK-S-66_t1','MK-S-66_t2','MK-S-65_t1','MK-S-65_t2'): save(k+'r',A[::-1])
FADE={'standing','sitting','lying'}      # by day the room of these poses is the plate already: the repair fades in and out, the joins stay as they were
CANON={'day_belly_up':'MK-S-57_t1','day_belly_up_b':'MK-S-57b_t1','night_belly_up':'MK-S-58_t1','night_belly_up_b':'MK-S-58b_t1','day_standing_toy':'MK-R-03'}   # all clips of these poses are repaired: one outline for the pose
def ends(k,A):
    x0,y0,x1,y1=I[k]['box']; n=len(A); A=A.copy(); R=np.ones(n,np.float32)
    for pose,idx in((I[k]['start'],lambda i:i),(I[k]['end'],lambda i:n-1-i)):
        if pose in CANON:
            c=CANON[pose]; b=I[c]['box']; C=np.zeros((1280,720),np.float32); C[b[1]:b[3],b[0]:b[2]]=np.load(D+c+'_A.npz')['A'][0].astype(np.float32)/255; C=C[y0:y1,x0:x1]
            for i in range(5): u=1-i/5; A[idx(i)]=C*u+A[idx(i)]*(1-u)
        elif pose in FADE and I[k]['phase']=='day':
            for i in range(12): R[idx(i)]=min(R[idx(i)],float(ss(np.float32(i),0,12)))
    return A,R
def save(k,A):
    A,R=ends(k,A)
    x0,y0,x1,y1=I[k]['box']; n=len(A); os.makedirs(D+'out',exist_ok=True)
    for fl in I[k]['files']:
        b,c=[(bb,cc) for kk,(bb,cc) in M.items() if cc['file']==fl][0]; v=dec(b+fl).copy(); rx0,ry0,rx1,ry1=c['patch']['rect'] if 'patch' in c else (0,0,720,1280); ph='morning' if '__morning' in fl else 'evening' if '__evening' in fl else I[k]['phase']; pf=plate(ph); P=pf[y0:y1,x0:x1].astype(np.float32); Zn=zone(k,y1-y0,x1-x0); cx0,cy0,cx1,cy1=max(x0,rx0),max(y0,ry0),min(x1,rx1),min(y1,ry1)
        for t in range(n):
            w=R[t]*(zwide(k,Zn,A[t],t) if wide(k) else Zn)*(1-A[t]); w=w*(float(np.clip((t-WIN[k][0])/(WIN[k][1]-WIN[k][0]),0,1)) if k in WIN else 1); w=w[cy0-y0:cy1-y0,cx0-x0:cx1-x0,None]; s=(slice(cy0-ry0,cy1-ry0),slice(cx0-rx0,cx1-rx0)); v[t][s]=np.clip(np.rint(v[t][s]*(1-w)+P[cy0-y0:cy1-y0,cx0-x0:cx1-x0]*w),0,255).astype(np.uint8)
        q=D+'out/'+os.path.basename(fl); enc(v,q,20); print(fl,os.path.getsize(b+fl)//1024,'->',os.path.getsize(q)//1024,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='view': view(sys.argv[2],[int(t) for t in sys.argv[3].split(',')],float(sys.argv[4]) if len(sys.argv)>4 else 1.5,[int(v) for v in sys.argv[5].split(',')] if len(sys.argv)>5 else None)
    elif sys.argv[1]=='save':           # masks are there already, only the files are written again
        for k in sys.argv[2:]:
            A=np.load(D+k+'_A.npz')['A'].astype(np.float32)/255; save(k,A)
            if k in('MK-S-66_t1','MK-S-66_t2','MK-S-65_t1','MK-S-65_t2'): save(k+'r',A[::-1])
    else:
        for k in sys.argv[1:]: run(k)
