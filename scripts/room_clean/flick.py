import numpy as np,cv2,sys
for k,o in(('MK-S-69_b','69_out'),('MK-S-67_a','67_out'),('MK-S-64_v5a',None),('MK-S-64_v5b',None),('MK-S-59_v4a',None),('MK-S-59_v4b',None),('MK-S-68_a',None)):
    try: O=np.load(f'build/clean/{o or k+"_out"}.npy',mmap_mode='r')
    except Exception: continue
    F=np.load(f'build/clean/{k}.npz')['F'][...,::-1]; M=np.load(f'build/clean/{k}_m.npz')['M']; n=len(O); r=[]
    for t in range(1,n-1):
        m=cv2.resize(M[t],(F.shape[2],F.shape[1]))>127; ring=(cv2.dilate(m.astype(np.uint8),np.ones((15,15),np.uint8))>0)&~(cv2.erode(m.astype(np.uint8),np.ones((7,7),np.uint8))>0)
        s=lambda V:np.abs(V[t+1].astype(np.float32)-2*V[t].astype(np.float32)+V[t-1].astype(np.float32)).mean(2)
        a=s(O);b=s(F); ex=cv2.GaussianBlur(np.clip(a-b,0,None),(0,0),2); r.append((a[ring].mean(),b[ring].mean(),ex.max(),t,np.unravel_index(ex.argmax(),ex.shape)[::-1]))
    r2=sorted(r,key=lambda x:-x[2])[:4]; ar=(M>127).sum((1,2)).astype(float); ja=np.abs(np.diff(ar))/ar[1:]
    print(k,'ring new/old',round(np.mean([x[0] for x in r]),2),round(np.mean([x[1] for x in r]),2),'worst',[(x[3],round(float(x[2]),1),tuple(int(v) for v in x[4])) for x in r2],'area jumps',[(int(i),round(float(ja[i]),2)) for i in np.argsort(-ja)[:3]])
