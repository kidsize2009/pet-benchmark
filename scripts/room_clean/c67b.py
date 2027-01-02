from c67 import *
def box(b,f):
    X=np.arange(w,dtype=np.float32);Y=np.arange(h,dtype=np.float32); s=lambda v,a,c:np.clip((v-a)/f+.5,0,1)*np.clip((c-v)/f+.5,0,1)
    u=s(X,b[0],b[2])[None]*s(Y,b[1],b[3])[:,None]; return u*u*(3-2*u)
k='MK-S-67_a'; F=np.load(f'build/clean/{k}.npz')['F'].astype(np.float32); n=len(F)
from comp import fillgaps
A=np.array([dogalpha(m,w,h,1.2) for m in fillgaps(np.load(f'build/clean/{k}_m.npz')['M'])]); A[:3]=A[3]; med=np.median(F[90:140:6],axis=0); C=cushion(med); np.save('build/clean/C_night.npy',C)
z1=box((290,165,352,292),10); z2=box((292,214,414,300),10)
out=[]
for t in range(n):
    f=level(F[t],P,np.maximum(A[t],C)); a=np.maximum(A[t],C)
    if t<41: a=np.maximum(a,z1*np.clip((41-t)/5,0,1))
    if 26<t<68: a=np.maximum(a,z2*np.clip((t-26)/4,0,1)*np.clip((68-t)/6,0,1))
    o=f*a[...,None]+P*(1-a[...,None]); s=float(ss(t,3,22)); o=f*(1-s)+o*s
    out.append(np.clip(np.rint(o),0,255).astype(np.uint8))
out=np.array(out)[...,::-1]; out,D,wt=fix(out,x0,y0,1163,log=print)
np.save('build/clean/67_out.npy',out)
old=F
def zz(im,g=.62): return np.clip((im/255.)**g*255,0,255).astype(np.uint8)
r=[]
for i in (0,10,22,30,34,38,46,54,62,72,90,144): 
    q=np.hstack([zz(old[i][...,::-1]),zz(out[i].astype(np.float32))])[110:410]; cv2.putText(q,str(i),(5,20),0,.6,(0,255,255),2); r.append(q)
cv2.imwrite('/home/claude/ph/c67v.jpg',np.vstack([np.hstack(r[i:i+2]) for i in range(0,12,2)]),[1,90])
