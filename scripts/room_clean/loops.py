"""door-lying loops, curl-up loops, the two anchors"""
import sys; sys.path.insert(0,'/home/claude/ph')
from comp import *; import cv2,os
def png(p,r): return cv2.imread(p)[r[1]:r[3],r[0]:r[2],::-1].astype(np.float32)
AN='out/retakes-0138/anchors/'
def day64(k):
    import c69
    r=(340,760,720,1280); P=c69.plate('day',r); F=np.load(f'build/clean/{k}.npz')['F'].astype(np.float32); M=np.load(f'build/clean/{k}_m.npz')['M']; n,h,w=F.shape[:3]
    Y=np.arange(h,dtype=np.float32)[:,None].repeat(w,1); floor,B=c69.zones(h,w,340,760); A=[dogalpha(m,w,h,1.0) for m in fillgaps(M,1)]; SH=c69.shadows(F,P,A,floor)
    an=c69.compose(png(AN+'MK-S-64_from_S-69B.png',r),P,A[0] if A[0].sum()>1000 else A[3],floor,B*c69.close(A[0] if A[0].sum()>1000 else A[3]))[0]
    return np.array([np.clip(np.rint(c69.compose(F[t],P,A[t],floor,B*c69.close(A[t]),w=SH[t])[0]),0,255).astype(np.uint8) for t in range(n)])[...,::-1],an[...,::-1],F
def night59(k):
    import c67
    r=(0,786,480,1280); P=c67.P; C=np.load('build/clean/C_night.npy'); F=np.load(f'build/clean/{k}.npz')['F'].astype(np.float32); M=np.load(f'build/clean/{k}_m.npz')['M']; n,h,w=F.shape[:3]
    A=[dogalpha(m,w,h,1.2) for m in fillgaps(M,4)]
    # the front of the cushion comes from the repaired S-67 (it never moves)
    S=np.median(np.load('build/clean/67_out.npy',mmap_mode='r')[100:141:5],axis=0)[...,::-1].astype(np.float32)
    Y=np.arange(h,dtype=np.float32)[:,None].repeat(w,1); front=np.clip((Y-318)/6,0,1)*np.clip(C*1.0,0,1)
    def one(f,dog):
        f=level(f,P,np.maximum(dog,C)); a=np.maximum(dog,C)[...,None]; o=f*a+P*(1-a)
        near=np.clip(G(cv2.dilate(dog,np.ones((19,19),np.uint8)),2.5),0,1); u=(front*(1-near))[...,None]; return o*(1-u)+S*u
    d0=A[0] if A[0].sum()>1000 else A[3]
    an=one(png(AN+'MK-S-59_from_S-67A.png',r),d0)
    return np.array([np.clip(np.rint(one(F[t],A[t])),0,255).astype(np.uint8) for t in range(n)])[...,::-1],an[...,::-1],F
if __name__=='__main__':
    for k in sys.argv[1:]:
        o,an,F=(day64 if '64' in k else night59)(k); np.save(f'build/clean/{k}_out.npy',o); np.save(f'build/clean/{k}_an.npy',an)
        g=.65 if '59' in k else .9; vz=lambda q:np.clip((np.clip(np.asarray(q,np.float32),0,255)/255.)**g*255,0,255).astype(np.uint8)
        r=[np.hstack([vz(F[t][...,::-1]),vz(o[t])]) for t in(0,40,80,len(o)-1)]+[np.hstack([vz(an),vz(np.abs(an-o[0])*8)])]
        r=[x[90:400] for x in r]; r.append(np.zeros_like(r[0])); cv2.imwrite(f'/home/claude/ph/L_{k}.jpg',np.vstack([np.hstack(r[i:i+2]) for i in(0,2,4)]),[1,90])
