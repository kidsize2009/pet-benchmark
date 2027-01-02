from c69 import *
r=(0,760,720,1280); k='MK-S-68_a'
F=np.load(f'build/clean/{k}.npz')['F']; M=np.load(f'build/clean/{k}_m.npz')['M']; n,h,w=F.shape[:3]; P=plate('day',r)
A=[dogalpha(m,w,h,1.0) for m in fillgaps(M)]; 
if A[0].sum()<1000 or abs(A[0].sum()-A[4].sum())>.25*A[4].sum(): A[0]=A[1]=A[2]=A[3]
Y=np.arange(h,dtype=np.float32)[:,None].repeat(w,1); X=np.arange(w,dtype=np.float32)[None].repeat(h,0)
C=np.zeros((h,w),np.float32); e=((X-217)/161)**2+((Y+760-1116)/72)**2; C=1-ss(e,.97,1.07)            # the cushion itself, not the floor behind it
floor=np.clip((Y-262)/8,0,1)*np.maximum(ss(X,345,385),ss(Y+760,1175,1190)); D=[];SH=[]                   # his shadow falls to the right; behind the cushion there is only the sun of the room
for t in range(n):
    f=level(F[t].astype(np.float32),P,A[t]); d=A[t]
    # the tail tip that the tracker misses: black on the light room, near him
    lf=G(f[...,0],.6); m=np.clip((P[...,0]-lf-22)/22,0,1)*np.clip((88-lf)/25,0,1)
    sol=(d>.5)|((C>.5)&(t<60)); bb=cv2.morphologyEx(((m>.25)|sol).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); nn,l=cv2.connectedComponents(bb); ids=np.unique(l[sol])
    nb=cv2.dilate((d>.5).astype(np.uint8),np.ones((121,121),np.uint8)); m=m*cv2.dilate(np.isin(l,ids[ids>0]).astype(np.uint8),np.ones((3,3),np.uint8))*nb
    d=np.maximum(d,np.clip(cv2.dilate(m.astype(np.float32),np.ones((2,2),np.uint8))*1.3,0,1))
    D.append(d); SH.append(np.maximum(shadow(f,P,d,floor*(1-C) if t<48 else floor,lo=3,hi=8),d*floor))
SH=tsmooth(SH)
import sys,os,json; sys.path.insert(0,'scripts/pack_v2'); import simple_profile as SP
pp=json.load(open('animals/mikki/animal.json')); R_=SP._phase_ratio(pp,'morning')[r[1]:r[3],r[0]:r[2]]; PM=plate('morning',r); XM=(np.clip((np.arange(720)-300)/32,0,1)[None]*np.clip((np.arange(1280)-800)/32,0,1)[:,None])[r[1]:r[3],r[0]:r[2]]
PX=P+(PM/R_-P)                     # the real morning room, in day colours, from the first frame on
top=ss(Y+760,945,970)              # above the rug the sunny-spot loops have the real room too
def morph(f,d,u):
    """the cushion springs back: its stripes move to where the room has them, no cross-fade of two patterns"""
    g=lambda z:np.clip(luma(z),0,255).astype(np.uint8); b=(cv2.dilate(C,np.ones((3,3),np.uint8))>.02)
    fl=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g(PX),g(np.where((b&(d<.3))[...,None],f,PX)),None); fl=G(fl,3)*C[...,None]
    A_=cv2.remap(f,X+fl[...,0]*u,Y+fl[...,1]*u,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); B_=cv2.remap(PX,X-fl[...,0]*(1-u),Y-fl[...,1]*(1-u),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); return A_*(1-u)+B_*u
T0,T1=55,74
out=[];rr=[]
for t in range(n):
    f=F[t].astype(np.float32); d=D[t]; Q=PX-(PX-P)*(XM*top)[...,None]*float(ss(t,100,185))
    fz=floor*(1-C) if t<48 else floor; o,a,f=compose(f,Q,d,fz,w=SH[t])
    if t<T1:
        u=float(ss(t,T0,T1))
        if t<=T0: cu=f
        else: cu=morph(f,cv2.dilate(d,np.ones((9,9),np.uint8)),u)
        dd=np.maximum(d,0)[...,None]; c=C[...,None]; o=o*(1-c)+(f*dd+cu*(1-dd))*c if t>T0 else f*c+o*(1-c); a=np.maximum(a,C*(1-u))
    s=float(ss(t,3,20)); o=f*(1-s)+o*s; out.append(np.clip(np.rint(o),0,255).astype(np.uint8))
    if t in(0,10,18,26,34,42,50,58,66,80,95,110,130,150,170,192):
        v=viz(f).copy()
        for mm,col in((d,(0,255,0)),(a,(0,0,255))):
            c_,_=cv2.findContours((mm>.5).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(v,c_,-1,col,1)
        q=np.hstack([v,viz(o)])[40:470]; cv2.putText(q,str(t),(5,20),0,.7,(0,0,255),2); rr.append(cv2.resize(q,None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA))
np.save(f'build/clean/{k}_out.npy',np.array(out)[...,::-1])
cv2.imwrite('/home/claude/ph/c68v.jpg',np.vstack([np.hstack(rr[i:i+2]) for i in range(0,16,2)]),[1,88])

# the last frame of this clip = first frame of the sunny-spot loops: their patch is x>300 y>800, the rest is the morning room
an=cv2.imread('out/retakes-0138/anchors/MK-S-61_from_S-68A.png')[...,::-1].astype(np.float32); Pf=cv2.imread('out/exp/e4b_raw_v2/mikki_room_v2_2_4/bg_day.png')[...,::-1].astype(np.float32); Pm=cv2.imread('out/exp/e4b_raw_v2/mikki_room_v2_2_4/bg_morning.png')[...,::-1].astype(np.float32)
Xf=(np.clip((np.arange(720)-300)/32,0,1)[None]*np.clip((np.arange(1280)-800)/32,0,1)[:,None]*ss(np.arange(1280,dtype=np.float32),945,970)[:,None])[...,None]; q=an*Xf+(Pm/SP._phase_ratio(pp,'morning'))*(1-Xf)
cv2.imwrite('out/retakes-0138/anchors/MK-S-61_clean_morning.png',np.clip(np.rint(q),0,255).astype(np.uint8)[...,::-1])
