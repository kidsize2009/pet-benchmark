import sys; sys.path.insert(0,'/home/claude/ph')
from comp import *; from cushion_fix import fix
import cv2
x0,y0,x1,y1=0,786,480,1280
def viz(im,g=.65): return np.clip((np.clip(im,0,255)/255.)**g*255,0,255).astype(np.uint8)[...,::-1]
Pf=cv2.imread('out/exp/e4b_raw_v2/mikki_room_v2_2_4/bg_night.png')[...,::-1]
P0=Pf[y0:y1,x0:x1].astype(np.float32); h,w=P0.shape[:2]
# the moonlight patch right behind the cushion is hidden by him in every other night pose
br=np.zeros((h,w),np.uint8); zone=np.zeros((h,w),bool); zone[236:272,128:224]=True
br[(luma(P0)>62)&zone&(P0[...,2]-P0[...,0]<60)]=255; br=cv2.dilate(br,np.ones((5,5),np.uint8)); br[:, :128]=0; br[:236]=0
P=cv2.inpaint(P0.astype(np.uint8),br,4,cv2.INPAINT_TELEA).astype(np.float32)
def cushion(F):
    """soft zone of the cushion, the same for all night curl-up clips"""
    b=((F[...,2]-F[...,0])>26).astype(np.uint8); z=np.zeros_like(b); cv2.ellipse(z,(216,340),(162,82),0,0,360,1,-1); b=b&z
    b=cv2.morphologyEx(b,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(61,61))); b=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    n,l,st,_=cv2.connectedComponentsWithStats(b); b=(l==1+st[1:,4].argmax()).astype(np.uint8)
    c,_=cv2.findContours(b,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.fillPoly(b,[cv2.convexHull(c[0])],1); b=cv2.dilate(b,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))); return G(b.astype(np.float32),2.0)
def tail(F,dog,C,box,th=17):
    """the thin tail tip that the tracker misses: dark, differs from the room, touches him"""
    x0,y0,x1,y1=box; d=G(np.abs(F-P).max(2),.7); m=((d>th)&(luma(F)<np.maximum(luma(P)-3,34))).astype(np.uint8); z=np.zeros_like(m); z[y0:y1,x0:x1]=1; m&=z
    solid=(np.maximum(dog,C)>.5).astype(np.uint8); m=cv2.morphologyEx(m|solid,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,l=cv2.connectedComponents(m); ids=np.unique(l[solid>0]); m=np.isin(l,ids[ids>0]).astype(np.uint8)
    # nothing wide: only a thin tail may be added
    add=m&(1-solid); core=cv2.morphologyEx(add,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))); add&=1-core
    n,l,st,_=cv2.connectedComponentsWithStats(add); add=np.isin(l,[i for i in range(1,n) if st[i,4]>=12]).astype(np.uint8)
    return np.clip(G(cv2.dilate(add,np.ones((3,3),np.uint8)).astype(np.float32),.8)*1.15,0,1)
if __name__=='__main__':
    k='MK-S-67_a'; F=np.load(f'build/clean/{k}.npz')['F'].astype(np.float32); n=len(F)
    A=np.load('build/clean/67_A.npy').astype(np.float32); med=np.median(F[90:140:6],axis=0); C=cushion(med); np.save('build/clean/C_night.npy',C)
    r=[]
    for i in (2,12,22,28,31,34,37,40,46,52,58,66):
        f=level(F[i],P,np.maximum(A[i],C)); v=viz(f).copy(); A[i]=np.maximum(A[i],tail(f,A[i],C,(290,170,420,300)))
        for mm,col in((A[i],(0,255,0)),(C,(0,0,255))):
            c,_=cv2.findContours((mm>.5).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(v,c,-1,col,1)
        a=np.maximum(A[i],C)[...,None]; o=viz(f*a+P*(1-a)); q=np.hstack([v[120:420],o[120:420]]); cv2.putText(q,str(i),(5,20),0,.6,(0,255,255),2); r.append(q)
    cv2.imwrite('/home/claude/ph/c67v.jpg',np.vstack([np.hstack(r[i:i+2]) for i in range(0,12,2)]),[1,88])
