"""Torn cut-out edges: dog out of the clip again, new contour, clean room (plate) behind, soft shadow."""
import sys,json,os; sys.path.insert(0,'/home/claude/ph')
from emask import *; from lib import M,R; from cfall import dec,enc
PP=R+'mikkibase/src/main/assets/packs/mikki_room_v2/'; INF=json.load(open('build/edge/info.json'))
CFG={'MK-S-50b':dict(y=205,still=[('day_chin_on_paws_b',(64,1030,112,1082))],hull=[(60,20,150,75)]),'MK-S-50b_fal':dict(y=213,hull=[(60,20,150,75)]),'MK-S-50_fal':dict(y=180,hull=[(70,15,150,60)],spots=[(140,134,166,162)]),'MK-S-60_v2':dict(y=185,only=38,hull=[(80,30,170,95)],hk=31),'MK-S-60_v2_fal':dict(y=165,only=38,hull=[(130,12,235,80)],hk=31),'MK-S-63':dict(y=205,toy=1,ns=5),'MK-S-63_3f':dict(y=205,toy=1,hull=[(40,95,140,175)],hk=15),'MK-S-64_c3':dict(y=92)}
SIG=dict(default=2.4)
def sams(k):
    p=f'build/edge/{k}_m.npz'; 
    if not os.path.exists(p): return None
    m=np.load(p)['M']; h,w=m.shape[1]//2,m.shape[2]//2; return [cv2.resize((x>0).astype(np.float32),(w,h),interpolation=cv2.INTER_AREA) for x in m]
def shade(f,P,a,y,s=4.0,lo=2.5):
    h,w=a.shape; ok=(cv2.dilate(a,K(7))<.05).astype(np.float32); d=(luma(P)-luma(f))*ok; n=G(ok,s); q=np.clip(G(d,s)/np.maximum(n,.02)-lo,0,None); r=q/np.maximum(G(luma(P),s),20); Y=np.arange(h,dtype=np.float32)[:,None]; return np.clip(r,0,.6)*np.clip((Y-y)/16,0,1)
def masks(k,F,P,ts=None):
    """masks are made once, on the day file, for all light versions"""
    S=sams(k); B=[]
    for t in ts if ts is not None else range(len(F)):
        f=level(F[t].astype(np.float32),P,(np.abs(F[t]-P).max(2)>25).astype(np.float32)); b,_=refine(f,P,raw(f,P,CFG[k]['y'],None if S is None else S[t],CFG[k].get('th',20),CFG[k].get('only'),CFG[k].get('ns',0)),CFG[k]['y'],*((38,45) if 'only' in CFG[k] else (50,28))); B.append(hull(b,CFG[k]['hull'],CFG[k].get('hk',25)) if 'hull' in CFG[k] else b)
    B=np.array(B)
    if ts is None:   # a crumb that lives one frame is not him, a fast tail is: only small differences from the majority of three are taken back
        Q=np.pad(B,((1,1),(0,0),(0,0)),'edge').astype(np.int8); J=((Q[:-2]+Q[1:-1]+Q[2:])>=2).astype(np.uint8); O=B.copy()
        for t in range(len(B)):
            for d,val,lim in((B[t]&(1-J[t]),0,26),(J[t]&(1-B[t]),1,40)):
                n,l,s,_=cv2.connectedComponentsWithStats(d)
                small=np.flatnonzero(s[:,4]<lim); small=small[small>0]; O[t][np.isin(l,small)]=val
        B=O
    return np.array([smooth(b,CFG[k].get('sig',SIG['default'])) for b in B])
def inner(f,a):
    lf=luma(f); lit=(lf-cv2.medianBlur(np.clip(lf,0,255).astype(np.uint8),7))>6; d=cv2.distanceTransform((a>.5).astype(np.uint8),cv2.DIST_L2,5); m=cv2.dilate(d,K(9)); c=((d>3)|(d>m*.6))&(a>.9)&~lit; c=c.astype(np.float32); n=G(c,2.0); C=np.stack([G(f[...,i]*c,2.0) for i in range(3)],-1)/np.maximum(n,1e-3)[...,None]; return np.where(n[...,None]>.02,C,f)
def comp(k,F,P,A,ts=None):
    ts=list(range(len(F))) if ts is None else ts; L=[level(F[t].astype(np.float32),P,A[i]) for i,t in enumerate(ts)]; S=[shade(L[i],P,A[i],CFG[k]['y']) for i in range(len(ts))]; S=tsmooth(S,1.5) if len(ts)>20 else S; O=[]
    for i in range(len(ts)):
        f=rim(L[i],inner(L[i],A[i]),A[i]); f=toyline(f,A[i]) if CFG[k].get('toy') else f; f=spots(f,CFG[k]['spots']) if 'spots' in CFG[k] else f; a=A[i][...,None]; O.append(np.clip(np.rint(f*a+P*(1-S[i][...,None])*(1-a)),0,255).astype(np.uint8))
    return ghost(k,L,P,A,O,ts)
def ghost(k,L,P,A,O,ts):
    """S-60: in the last three frames the wagging tail was faded out into the still picture; it gets its full colour back"""
    x0,y0,x1,y1=165,146,224,187
    for i,t in enumerate(ts):
        if k!='MK-S-60_v2' or t not in(117,118,119): continue
        f,p,a=L[i][y0:y1,x0:x1],P[y0:y1,x0:x1],A[i][y0:y1,x0:x1]; d=G(luma(p)-luma(f),.8); b=((d>{117:26,118:16,119:7}[t])&(cv2.dilate(a,K(3))<.9)).astype(np.uint8); b=cv2.morphologyEx(b,cv2.MORPH_OPEN,K(3)); n,l,s,_=cv2.connectedComponentsWithStats(b); q=np.zeros_like(b)
        best=[j for j in range(1,n) if s[j,4]>=30 and s[j,3]>=.45*s[j,2]]      # the line of its shadow on the rug is flat, the tail is not
        if not best: continue
        q[l==max(best,key=lambda j:d[l==j].sum())]=1
        q=cv2.morphologyEx(q|(a>.5).astype(np.uint8),cv2.MORPH_CLOSE,K(9))&cv2.dilate(q,K(9))
        m=smooth(q,1.1,1.5,.2)[...,None]; c=np.array([24,25,27],np.float32); O[i][y0:y1,x0:x1]=np.clip(np.rint((O[i][y0:y1,x0:x1]*(1-m)+c*m)*(1-a[...,None])+O[i][y0:y1,x0:x1]*a[...,None]),0,255).astype(np.uint8)
    return O
def toyline(f,a):
    """S-63: the dashed light line of the old cut between the muzzle and the toy"""
    red=((f[...,0]>85)&(f[...,1]<.30*f[...,0])&(f[...,2]<.36*f[...,0])).astype(np.uint8); red=cv2.morphologyEx(red,cv2.MORPH_OPEN,K(3)); red=cv2.morphologyEx(red,cv2.MORPH_CLOSE,K(3)); near=cv2.dilate(red,K(13)); full=cv2.morphologyEx(red,cv2.MORPH_CLOSE,K(5))
    n,lb,st,_=cv2.connectedComponentsWithStats(red); big=[q for q in range(1,n) if st[q,4]>250 and st[q,1]+st[q,3]>225]
    if not big: return f
    near[:max(0,min(st[q,1] for q in big)-4)]=0; mn=f.min(2); w=((mn>60)&(f[...,2]>.45*f[...,0])&(near>0)&(red==0)&(cv2.erode(full,K(5))==0)).astype(np.uint8); w=cv2.dilate(w,K(3))*cv2.erode((a>.5).astype(np.uint8),K(7))
    if not w.any(): return f
    g=np.clip(f,0,255).astype(np.uint8); r=cv2.inpaint(g,w,3,cv2.INPAINT_TELEA).astype(np.float32); m=np.clip(G(w.astype(np.float32),.6)*1.2,0,1)[...,None]; return f*(1-m)+r*m
OWN={'day_rest':'MK-S-25','day_window':'MK-S-28','day_chin_on_paws':'MK-S-50_fal','day_chin_on_paws_b':'MK-S-50b_fal','day_chew_toy':'MK-S-63','day_chew_toy_b':'MK-S-63_3f','day_frog_sploot':'MK-S-60_v2'}
def ends(k,A):
    """a pose has one outline: the first and last frames of every clip of the pose use the mask of its first clip (fade over 5 frames).
    At the other ends (standing, sitting, lying) the room of the clip stays, because the neighbours there are not repaired."""
    c=[cc for kk,(bb,cc) in M.items() if kk==k+'__day'][0]; x0,y0,x1,y1=INF[k]['box']; n=len(A); A=A.copy(); R=np.ones(n,np.float32)
    for pose,idx in((c['poseStart'],lambda i:i),(c['poseEnd'],lambda i:n-1-i)):
        if pose in OWN:
            p=f'build/edge/canon_{pose}.npy'
            if OWN[pose]==k and idx(0)==0: f=np.zeros((1280,720),np.float32); f[y0:y1,x0:x1]=A[0]; np.save(p,f)
            C=np.load(p)[y0:y1,x0:x1]
            for i in range(5): w=1-i/5; A[idx(i)]=C*w+A[idx(i)]*(1-w)
        else:
            for i in range(12): R[idx(i)]=min(R[idx(i)],ss(np.float32(i),0,12))
    for p,b in CFG.get(k,{}).get('still',[]):       # a part that does not move takes the better outline of the twin clip
        C=np.load(f'build/edge/canon_{p}.npy')[b[1]:b[3],b[0]:b[2]]; A[:,b[1]-y0:b[3]-y0,b[0]-x0:b[2]-x0]=C
    return A,R
def plate(ph): return cv2.imread(PP+f'bg_{ph}.png')
def view(ks,ts,s):
    r=[]
    for k in ks:
        x0,y0,x1,y1=INF[k]['box']; P=plate('day')[y0:y1,x0:x1,::-1].astype(np.float32); F=np.load(f'build/edge/{k}.npz')['F']; A=masks(k,F,P,ts); O=comp(k,F,P,A,ts)
        for i,t in enumerate(ts): r.append(np.hstack([cv2.resize(q[...,::-1],None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC) for q in(F[t],O[i])]))
    W=max(q.shape[1] for q in r); cv2.imwrite('/home/claude/ph/ev.jpg',np.vstack([np.pad(q,((0,0),(0,W-q.shape[1]),(0,0))) for q in r]),[1,90])
def run(k):
    x0,y0,x1,y1=INF[k]['box']; Pd=plate('day')[y0:y1,x0:x1,::-1].astype(np.float32); A=masks(k,np.load(f'build/edge/{k}.npz')['F'],Pd); A,_=ends(k,A); np.savez_compressed(f'build/edge/{k}_A.npz',A=(A*255).astype(np.uint8)); os.makedirs('build/edge/out',exist_ok=True)
    for fl in INF[k]['files']:
        b=[bb for kk,(bb,cc) in M.items() if cc['file']==fl][0]; cc_=[cc for kk,(bb,cc) in M.items() if cc['file']==fl][0]; v=dec(b+fl); assert 'patch' not in cc_,fl; pf=plate('morning' if '__morning' in fl else 'evening' if '__evening' in fl else 'day'); P=pf[y0:y1,x0:x1,::-1].astype(np.float32); O=comp(k,v[:,y0:y1,x0:x1,::-1],P,A); out=np.repeat(pf[None],len(v),0)
        for t in range(len(v)): out[t,y0:y1,x0:x1]=O[t][...,::-1]
        q='build/edge/out/'+os.path.basename(fl); enc(out,q,18); print(fl,os.path.getsize(b+fl)//1024,'->',os.path.getsize(q)//1024,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='view': view(sys.argv[2].split(','),[int(t) for t in sys.argv[3].split(',')],float(sys.argv[4]))
    else:
        for k in sys.argv[1:]: run(k)
