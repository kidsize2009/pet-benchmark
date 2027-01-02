from edge2 import *
def ringflick(k):
    x0,y0,x1,y1=INF[k]['box']; A=np.load(f'build/edge/{k}_A.npz')['A'].astype(np.float32)/255; f0=[f for f in INF[k]['files'] if '__' not in f][0]; b=[bb for kk,(bb,cc) in M.items() if cc['file']==f0][0]
    o=dec(b+f0)[:,y0:y1,x0:x1].astype(np.float32).mean(3); n=dec('build/edge/out/'+os.path.basename(f0))[:,y0:y1,x0:x1].astype(np.float32).mean(3); r=[]
    for t in range(1,len(n)):
        ring=(cv2.dilate(A[t],K(5))>.05)&(cv2.erode(A[t],K(5))<.95); r.append([np.abs(v[t]-v[t-1])[ring].mean() for v in(o,n)]+[np.percentile(np.abs(v[t]-v[t-1])[ring],99) for v in(o,n)])
    r=np.array(r); print(k,'mean old/new',r[:,:2].mean(0).round(2),'p99',r[:,2:].mean(0).round(1),'worst',r[:,2:].max(0).round(0),'at',r[:,3].argmax()+1,'area step',np.abs(np.diff(A.sum((1,2)))).max().round(0))
for k in sys.argv[1:]: ringflick(k)
