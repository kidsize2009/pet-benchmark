import sys; sys.path.insert(0,'/home/claude/ph')
from lib import *; from cfall import dec; import json,os
P=R+'mikkibase/src/main/assets/packs/mikki_room_v2/'
C=(40,820,420,1200); T=(40,640,420,1200); W=(0,700,720,1280)
L2={'MK-E-04_t2':W,'MK-E-05_t1':W,'MK-E-05_t2':W,'MK-E-06_t1':W,'MK-E-06_t2':W,'MK-V-10':T,'MK-H-09-2x-all':T,**{k:C for k in 'MK-S-67_a MK-S-35 MK-S-36 MK-G-03 MK-G-08 MK-V-12 MK-G-04 MK-R-03 MK-G-02 MK-S-10 MK-S-11 MK-V-15 MK-S-48 MK-V-09 MK-G-07 MK-G-13 MK-V-13 MK-S-12 MK-S-05 MK-S-06 MK-S-14 MK-S-15 MK-S-66_t1 MK-S-66_t1r MK-S-66_t2 MK-S-66_t2r MK-G-06 MK-H-08 MK-S-52 MK-H-02'.split()}}
import sys as _s
L={a.split(':')[0]:{'C':C,'T':T,'W':W,'B':(0,820,460,1200)}[a.split(':')[1]] for a in _s.argv[1:]} or L2
INF=json.load(open('build/room/info.json')) if os.path.exists('build/room/info.json') else {}
for k,bx in L.items():
    c0=[(kk,v) for kk,v in M.items() if kk.split('__')[0]==k]; kk,(b,c)=next(x for x in c0 if x[0].split('__')[1] in('day','night')); ph=c['phase']
    if os.path.exists(f'build/room/{k}.npz') and k in INF: continue
    pl=cv2.imread(P+f'bg_{ph}.png'); v=dec(b+c['file']); x0,y0,x1,y1=c['patch']['rect'] if 'patch' in c else (0,0,720,1280); full=np.repeat(pl[None],len(v),0); full[:,y0:y1,x0:x1]=v
    np.savez(f'build/room/{k}.npz',F=full[:,bx[1]:bx[3],bx[0]:bx[2]][...,::-1]); INF[k]=dict(box=list(bx),phase=ph,start=c['poseStart'],end=c['poseEnd'],n=len(v),files=sorted({cc['file'] for _,(bb,cc) in c0})); print(k,INF[k],flush=True)
    json.dump(INF,open('build/room/info.json','w'),indent=1)
