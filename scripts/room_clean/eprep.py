import sys; sys.path.insert(0,'/home/claude/ph')
from lib import *; from cfall import dec
from cut import box
import json
P=R+'mikkibase/src/main/assets/packs/mikki_room_v2/'
ids=['MK-S-50b','MK-S-50b_fal','MK-S-50_fal','MK-S-60_v2','MK-S-60_v2_fal','MK-S-63','MK-S-63_3f','MK-S-64_c3']; info={}; ims=[]
for k in ids:
    b,c=M[k+'__day']; v=dec(b+c['file']); pl=cv2.imread(P+'bg_day.png'); x0,y0,x1,y1=c['patch']['rect'] if 'patch' in c else (0,0,720,1280); bx=[999,9999,0,0]; full=np.repeat(pl[None],len(v),0); full[:,y0:y1,x0:x1]=v
    for i in range(0,len(v),10):
        q=box(full[i],pl,20); bx=[min(bx[0],q[0]),min(bx[1],q[1]),max(bx[2],q[2]),max(bx[3],q[3])]
    a,b_,c_,d=[int(t) for t in bx]; a-=a%2; b_-=b_%2; c_-=(c_-a)%2; d-=(d-b_)%2
    np.savez(f'build/edge/{k}.npz',F=full[:,b_:d,a:c_][...,::-1]); info[k]=dict(box=[a,b_,c_,d],rect=[x0,y0,x1,y1],n=len(v),files=sorted({cc['file'] for kk,(bb,cc) in M.items() if kk.split('__')[0]==k})); print(k,info[k])
    F=full[0,b_:d,a:c_].copy(); h,w=F.shape[:2]
    for x in range(0,w,50): cv2.line(F,(x,0),(x,h),(0,255,255),1); cv2.putText(F,str(x),(x+2,10),0,.35,(0,255,0),1)
    for y in range(0,h,50): cv2.line(F,(0,y),(w,y),(0,255,255),1); cv2.putText(F,str(y),(2,y+10),0,.35,(0,255,0),1)
    z=np.zeros((470,500,3),np.uint8); z[:min(h,470),:min(w,500)]=F[:470,:500]; cv2.putText(z,k,(5,462),0,.5,(255,255,255),1); ims.append(z)
json.dump(info,open('build/edge/info.json','w'),indent=1); cv2.imwrite('/home/claude/ph/epts.jpg',np.vstack([np.hstack(ims[:4]),np.hstack(ims[4:])]),[1,90])
