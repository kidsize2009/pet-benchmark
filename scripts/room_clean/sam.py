import sys,numpy as np,cv2,os,time,torch
torch.set_num_threads(2)
from ultralytics.models.sam import SAM2VideoPredictor
# args: npz out points "x,y,l;..." ; gamma
inp,out,pts=sys.argv[1:4]; g=float(sys.argv[4]) if len(sys.argv)>4 else 1.0; rng=sys.argv[5] if len(sys.argv)>5 else None
F=np.load(inp)['F']; 
if rng: a,b=map(int,rng.split(':')); F=F[a:b]
h,w=F.shape[1:3]; tmp=out+'.avi'
vw=cv2.VideoWriter(tmp,cv2.VideoWriter_fourcc(*'MJPG'),24,(w*2,h*2)); vw.set(cv2.VIDEOWRITER_PROP_QUALITY,98)
lut=(np.power(np.arange(256)/255.,g)*255).astype(np.uint8)
for f in F: vw.write(cv2.resize(cv2.LUT(f[...,::-1].copy(),lut),(w*2,h*2),interpolation=cv2.INTER_CUBIC))
vw.release()
P=[[float(x) for x in p.split(',')] for p in pts.split(';')]
pr=SAM2VideoPredictor(overrides=dict(conf=0.1,task='segment',mode='predict',imgsz=int(os.environ.get('IMGSZ','1024')),model='/home/claude/seg/'+os.environ.get('SAM','sam2.1_b.pt'),device='cpu',save=False,verbose=False))
M=[];t=time.time()
for i,r in enumerate(pr(source=tmp,stream=True,points=[[[p[0]*2,p[1]*2] for p in P]],labels=[[int(p[2]) for p in P]])):
    m=r.masks.data[0].numpy().astype(np.uint8)*255 if r.masks is not None and len(r.masks.data) else np.zeros((h*2,w*2),np.uint8)
    if m.shape!=(h*2,w*2): m=cv2.resize(m,(w*2,h*2))
    M.append(m)
    if i%20==0: print(i,round(time.time()-t,1),int((m>0).sum()),flush=True)
np.savez_compressed(out,M=np.array(M)); os.remove(tmp); print('done',len(M))
