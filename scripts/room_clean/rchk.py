"""python3 rchk.py id [frames] : before | after around him, many frames; numbers: what of him was lost, what is left of the old room"""
from edge2 import *
I=json.load(open('build/room/info.json'))
def go(k,ts=None,s=1.0,crop=None,out=None):
    x0,y0,x1,y1=I[k]['box']; fl=[f for f in I[k]['files'] if '__' not in f or len(I[k]['files'])==1][0]; b,c=[(bb,cc) for kk,(bb,cc) in M.items() if cc['file']==fl][0]; o=dec(b+fl); n=dec('build/room/out/'+os.path.basename(fl)); assert len(o)==len(n); rx,ry=c['patch']['rect'][:2] if 'patch' in c else (0,0); P=plate(I[k]['phase']); ni=I[k]['phase']=='night'; g=(np.power(np.arange(256)/255.,.55)*255).astype(np.uint8)
    A=np.load(f'build/room/{k.rstrip("r") if k.endswith("r") else k}_A.npz')['A']; A=A[::-1] if k.endswith('r') else A
    def full(v): z=P.copy(); z[ry:ry+v.shape[0],rx:rx+v.shape[1]]=v; return z[y0:y1,x0:x1]
    L=[];D=[]
    for t in range(len(n)):
        fo,fn=full(o[t]).astype(np.float32),full(n[t]).astype(np.float32); d=np.abs(fo-fn).max(2); lo=luma(fo[...,::-1]); p=P[y0:y1,x0:x1].astype(np.float32); dark=(lo<(24 if ni else 62))&(luma(p[...,::-1])-lo>(14 if ni else 40)); q=cv2.erode(((d>(12 if ni else 28))&dark).astype(np.uint8),K(3)); L.append(int(q.sum()))
        r=(np.abs(G(fn,1.5)-G(p,1.5)).max(2)>(10 if ni else 16))&(A[t]<3); r[int(1030-y0):]=0; D.append(int(r.sum()))
    L=np.array(L); D=np.array(D); w=L.argsort()[-5:][::-1]; print(k,'taken dark px: max',L.max(),'at',w,L[w],'| old room left: max',D.max(),'at',D.argmax())
    ts=ts or sorted(set(list(np.linspace(0,len(n)-1,14).astype(int))+[int(w[0]),int(D.argmax())])); cr=crop or (0,0,x1-x0,y1-y0); R=[]
    for t in ts:
        z=np.hstack([full(v[t])[cr[1]:cr[3],cr[0]:cr[2]] for v in(o,n)]); z=g[z] if ni else z; z=cv2.resize(z,None,fx=s,fy=s,interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC); cv2.putText(z,f'{k} {t}',(5,16),0,.5,(0,255,255),1); R.append(z)
    nc=2 if R[0].shape[1]>700 else 3; R+= [np.zeros_like(R[0])]*((-len(R))%nc); cv2.imwrite(out or f'/home/claude/ph/rc_{k}.jpg',np.vstack([np.hstack(R[i:i+nc]) for i in range(0,len(R),nc)]),[1,88])
if __name__=='__main__':
    a=sys.argv; go(a[1],[int(x) for x in a[2].split(',')] if len(a)>2 and a[2]!='-' else None,float(a[3]) if len(a)>3 else 1.0,[int(x) for x in a[4].split(',')] if len(a)>4 else None)
