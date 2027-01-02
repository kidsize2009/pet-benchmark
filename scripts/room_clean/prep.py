import sys,os,json,numpy as np; sys.path.insert(0,'scripts/pack_v2'); sys.path.insert(0,'/home/claude/ph'); os.environ['PACK_V2_WORK_DIR']='build/w0138'
import simple_profile as SP
from matte import Net
import cv2
pp=json.load(open('animals/mikki/animal.json')); jobs=json.load(open('jobs_0138.json'))['takes']
net=None
for t in jobs:
    k=t['take']; o=f'build/clean/{k}.npz'
    if os.path.exists(o): continue
    if len(sys.argv)>1 and k not in sys.argv[1].split(','): continue
    pl=SP._plate(pp,t['base_phase']); raw=t['raw']; N=SP._count_frames(raw)
    info,p=SP._measure_registration(raw,pl,N); print(k,N,info,flush=True)
    x0,y0,x1,y1=t['rect']; F=[];A=[]
    for i,f,valid in SP._aligned_frames(raw,p,t['base_phase'],pl,N):
        if valid is not None: f[~valid]=pl[~valid]
        u=np.clip(np.rint(f),0,255).astype(np.uint8)[y0:y1,x0:x1]; F.append(u)
    np.savez(o,F=np.array(F)); print('done',k,len(F),flush=True)
