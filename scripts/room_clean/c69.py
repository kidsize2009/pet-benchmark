import sys; sys.path.insert(0,'/home/claude/ph')
from comp import *
import cv2
R0=(340,700,720,1280)
def plate(ph,r): return cv2.imread(f'out/exp/e4b_raw_v2/mikki_room_v2_2_4/bg_{ph}.png')[r[1]:r[3],r[0]:r[2],::-1].astype(np.float32)
def viz(im,g=.85): return np.clip((np.clip(im,0,255)/255.)**g*255,0,255).astype(np.uint8)[...,::-1]
def compose(F,P,dog,floor,wall=None,w=None):
    F=level(F,P,dog); w=shadow(F,P,dog,floor) if w is None else w
    P0=P
    if wall is not None:
        # his soft shadow on the door: the wood of the room, only darker
        ok=(cv2.dilate(dog,np.ones((5,5),np.uint8))<.05).astype(np.float32); q=G((luma(P)-luma(F))*ok,5)/np.maximum(G(ok,5),.02)
        q=np.clip(q-4,0,None)*wall*np.clip(G(ok,5)*4,0,1); P=P*(1-np.clip(q/np.maximum(G(luma(P),5),20),0,.8))[...,None]
    a=np.maximum(dog,w); a=fillholes(np.where(floor>.5,cv2.morphologyEx(a,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))),a))
    # the faint rim of the shadow, too weak for the mask: only its darkness is carried over
    dk=np.clip(G((luma(P)-luma(F))*(dog<.5),3),0,7)*floor*G(cv2.dilate((np.maximum(a,0)>.4).astype(np.float32),np.ones((25,25),np.uint8)),6)
    B=P-(dk*(1-a))[...,None]
    return F*a[...,None]+B*(1-a[...,None]),a,F
def nobowls(h,w,dy):
    """the two steel bowls always come from the room"""
    z=np.ones((h,w),np.float32); cv2.rectangle(z,(166,252+dy),(306,294+dy),0,-1); return G(z,2.5)
def shadows(F,P,A,floor): return tsmooth([np.maximum(shadow(level(F[t],P,A[t]),P,A[t],floor),A[t]*floor) for t in range(len(F))])
def rug(h,w,x0,y0):
    """how far a pixel lies below the upper edge of the rug (room pixels)"""
    Y=np.arange(h,dtype=np.float32)[:,None]+y0; X=np.arange(w,dtype=np.float32)[None]+x0; return Y-(1013+12*((X-560)/160)**2)
def sideways(h,w,x0): return np.clip((np.arange(w,dtype=np.float32)[None]+x0-422)/22,0,1).repeat(h,0)      # the armchair on the left is never in his shadow: the model only painted it darker
def zones(h,w,x0,y0):
    """rug: his sunlit shadow comes from the clip. Boards between wall and rug: the room's own boards, only darker close to him, never the model's boards"""
    d=rug(h,w,x0,y0); s=sideways(h,w,x0)*nobowls(h,w,700-y0); Y=np.arange(h,dtype=np.float32)[:,None]+y0; return np.clip((d+2)/6,0,1)*s, np.clip((Y-948)/16,0,1)*(1-np.clip((d+2)/6,0,1))*s
def close(dog): return np.clip(G(cv2.dilate((dog>.5).astype(np.float32),np.ones((31,31),np.uint8)),12)*1.1-.1,0,1)
if __name__=='__main__':
    bowls=lambda x0,y0:0
    k='MK-S-69_b'; F=np.load(f'build/clean/{k}.npz')['F'].astype(np.float32); M=np.load(f'build/clean/{k}_m.npz')['M']; n,h,w=F.shape[:3]; P=plate('day',R0)
    A=[dogalpha(m,w,h,1.0) for m in fillgaps(M)]; Y=np.arange(h,dtype=np.float32)[:,None].repeat(w,1)
    floor,B=zones(h,w,R0[0],R0[1]); wall=(1-np.clip((Y-248)/16,0,1))*sideways(h,w,R0[0])
    X=np.arange(w,dtype=np.float32)[None].repeat(h,0)
    for t in range(60):
        # the tail tip that the tracker misses: black on light wood, left of him
        f=level(F[t],P,A[t]); lf=G(luma(f),.6); m=np.clip((luma(P)-lf-25)/25,0,1)*np.clip((85-lf)/25,0,1)*(X<165)*(X>66)*(Y<300)
        b=((m>.35)|(A[t]>.5)).astype(np.uint8); nn,l=cv2.connectedComponents(b); ids=np.unique(l[A[t]>.6]); m=m*cv2.dilate(np.isin(l,ids[ids>0]).astype(np.uint8),np.ones((3,3),np.uint8))
        A[t]=np.maximum(A[t],np.clip(cv2.dilate(m.astype(np.float32),np.ones((2,2),np.uint8))*1.2,0,1))
    for t in range(44,n):
        # the name tag and the chest between his two front paws
        b=(A[t]>.5).astype(np.uint8); q=cv2.morphologyEx(b,cv2.MORPH_CLOSE,np.ones((1,57),np.uint8)); q[:300]=0; q[:,:125]=0; q[:,240:]=0
        A[t]=np.maximum(A[t],np.clip(G(q.astype(np.float32),.9)*1.1,0,1)*(q|cv2.dilate(q,np.ones((3,3),np.uint8))))
    SH=shadows(F,P,A,floor)
    out=[];r=[]
    for t in range(n):
        wz=wall*float(1-ss(t,30,46))
        o,a,f=compose(F[t],P,A[t],floor,wz+B*close(A[t]),w=SH[t]); s=float(ss(t,3,26)); o=f*(1-s)+o*s; out.append(np.clip(np.rint(o),0,255).astype(np.uint8))
        if t in(0,8,14,20,26,32,40,50,60,80,110,144):
            v=viz(f).copy()
            for mm,col in((A[t],(0,255,0)),(a,(0,0,255))):
                c,_=cv2.findContours((mm>.5).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(v,c,-1,col,1)
            q=np.hstack([viz(f),v,viz(o)])[90:400]; cv2.putText(q,str(t),(5,20),0,.6,(0,0,255),2); r.append(cv2.resize(q,None,fx=.85,fy=.85,interpolation=cv2.INTER_AREA))
    np.save('build/clean/69_out.npy',np.array(out)[...,::-1])
    cv2.imwrite('/home/claude/ph/c69v.jpg',np.vstack([np.hstack(r[i:i+2]) for i in range(0,12,2)]),[1,90])
