"""THE QUIET ROOM: what changes outside the animal during a clip. For every clip 24 moments are compared with the room plate; per pixel the
largest minus the smallest difference, dark fur and its surroundings left out. Bright spots on the sheets still?.jpg are either his shadow or a
fault (a patch of light that crawls, a mark that vanishes in the last frames). The number sorts, the sheet is looked at, every suspicious tile
is opened at full size with diffrm.py over time. Found on 2 Jan 2027: S-68 (sun behind the cushion), S-69 (chair leg), G-08 (light on the floor)."""
from diffrm import *
import json
K=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n)); seen={}; T=[]
for k,(b,c) in sorted(M.items()):
    f=os.path.basename(c['file'])
    if f in seen or (('__morning' in f or '__evening' in f) and 'S-68' not in f and 'S-61' not in f): continue
    seen[f]=1; g,N=full(f,True); ph='night' if c['phase']=='night' else 'morning' if '__morning' in f else 'day'; pl=cv2.imread(P+f'bg_{ph}.png').astype(np.float32)[640:]; n=ph=='night'; pb=cv2.GaussianBlur(pl,(0,0),1.5); lp=pl.mean(2); hi=np.zeros(pl.shape[:2],np.float32); lo=np.full(pl.shape[:2],99,np.float32)
    for t in sorted({round(i*(N-1)/23) for i in range(24)}):
        q=g(t)[640:]; d=np.abs(cv2.GaussianBlur(q,(0,0),1.5)-pb).max(2); l=q.mean(2); dark=((l<(24 if n else 66))&(lp-l>(12 if n else 30))).astype(np.uint8); red=((q[...,2]>120)&(q[...,1]<75)).astype(np.uint8); wh=((l>200)&(d>40)).astype(np.uint8)
        m=cv2.morphologyEx(dark|red,cv2.MORPH_OPEN,K(5)); m=cv2.dilate(m,K(45))>0; hi=np.where(m,hi,np.maximum(hi,d)); lo=np.where(m,lo,np.minimum(lo,d))
    e=np.where(lo<90,hi-lo,0); e=cv2.erode(e,np.ones((3,3),np.uint8)); th=8 if n else 14; a=int((e>th).sum()); z=cv2.applyColorMap(np.clip(e*(10 if n else 6),0,255).astype(np.uint8),cv2.COLORMAP_INFERNO); z=cv2.resize(z,(234,208),interpolation=cv2.INTER_AREA); cv2.putText(z,f"{f[3:-4]} {a}",(3,11),0,.36,(255,255,255),1); T.append((a,f,z))
T.sort(key=lambda r:-r[0]); print([(a,f) for a,f,_ in T[:60]])
for p in range(0,len(T),64):
    Z=[z for _,_,z in T[p:p+64]]; Z+=[Z[0]*0]*(-len(Z)%8); cv2.imwrite(f'still{p//64}.jpg',np.vstack([np.hstack(Z[i:i+8]) for i in range(0,len(Z),8)]),[1,88])
