"""room against the plate over time, strongly amplified, whole lower half"""
from joins import *
import sys; J=sys.modules['joins']; J.EX=J.PK=J.FX='/nowhere/'
def sheet(name,ts,box,g,out,s=1.0,cols=6):
    f,N=full(name,True); ph='morning' if '__morning' in name else 'evening' if '__evening' in name else 'day'; pl=cv2.imread(P+f'bg_{ph}.png').astype(np.float32); x0,y0,x1,y1=box; r=[]
    for t in ts:
        t=min(t,N-1); z=f(t); d=cv2.GaussianBlur(z-pl,(0,0),1.0)[y0:y1,x0:x1]; a=np.clip(z[y0:y1,x0:x1],0,255).astype(np.uint8); b=np.clip(128+g*d,0,255).astype(np.uint8); q=np.vstack([a,b]); q=cv2.resize(q,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); cv2.putText(q,f'{t}/{N}',(4,14),0,.45,(0,0,255),1); r.append(q)
    r+=[r[0]*0]*(-len(r)%cols); cv2.imwrite(out,np.vstack([np.hstack(r[i:i+cols]) for i in range(0,len(r),cols)]),[1,88])
if __name__=='__main__':
    sheet('MK-S-68_a__morning.mp4',[0,4,10,16,20,26,34,44,54,64,74,84,94,104,120,150,180,999],(0,640,720,1280),6,'d68.jpg',.45)
    sheet('MK-S-69_b.mp4',[0,4,10,20,30,40,50,60,70,80,90,100,110,120,130,136,140,142,999],(200,640,720,1280),6,'d69.jpg',.5)
