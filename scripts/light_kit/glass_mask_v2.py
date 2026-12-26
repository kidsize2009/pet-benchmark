"""Vector glass mask for the Mikki room window (720x1280 plate, 8-bit, anti-aliased)."""
import numpy as np,cv2
from scipy.interpolate import PchipInterpolator
# coordinates: plate pixels = (x/3+10, y/3+380)
L,VL,VR,R=44.5,247,281.5,454
arcL=[(250,46),(226,41.5),(200,43.5),(170,55),(140,79),(113,111),(90,147),(71,190),(57,238),(48,288),(44.5,345)]
arcR=[(281.5,69),(320,92),(355,125),(388,168),(408,205),(426,248),(440,292),(450,338),(454,385)]
def smooth(p,k=12):
    p=np.array(p,float); t=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; s=np.linspace(0,t[-1],len(p)*k)
    return np.c_[PchipInterpolator(t,p[:,0])(s),PchipInterpolator(t,p[:,1])(s)]
AL,AR=smooth(arcL),smooth(arcR)
def ln(a,b): return lambda x:a[1]+(b[1]-a[1])*(x-a[0])/(b[0]-a[0])
b1t,b1b=ln((44,552),(454,585)),ln((44,583),(454,615))
b2t,b2b=ln((44,894.5),(454,896.5)),ln((44,927),(454,926))
b3t,b3b=ln((44,1220),(454,1193)),ln((44,1256),(454,1225))
sill=ln((44,1512),(365,1470.5))
dlt,dlb=ln((115,107),(247,243)),ln((93,130),(247,291))       # left diagonal: upper, lower edge
drt,drb=ln((388,171),(281.5,268)),ln((405,197),(281.5,292))  # right diagonal
chair=smooth([(454,1243),(432,1266),(417,1298),(406,1340),(397,1385),(382,1428),(366,1469)])
P=[]
a=AL[AL[:,1]<dlt(AL[:,0])]; P.append(np.r_[a,[(VL,dlt(VL))],[(VL,46)]])
a=AL[AL[:,1]>dlb(AL[:,0])]; P.append(np.r_[a,[(L,b1t(L))],[(VL,b1t(VL))],[(VL,dlb(VL))]])
a=AR[AR[:,1]<drt(AR[:,0])]; P.append(np.r_[a,[(VR,drt(VR))]])
a=AR[AR[:,1]>drb(AR[:,0])]; P.append(np.r_[a,[(R,b1t(R))],[(VR,b1t(VR))],[(VR,drb(VR))]])
for t,b in((b1b,b2t),(b2b,b3t)):
    for x0,x1 in((L,VL),(VR,R)): P.append(np.array([(x0,t(x0)),(x1,t(x1)),(x1,b(x1)),(x0,b(x0))]))
P.append(np.array([(L,b3b(L)),(VL,b3b(VL)),(VL,sill(VL)),(L,sill(L))]))
P.append(np.r_[[(VR,b3b(VR))],[(R,b3b(R))],chair,[(VR,sill(VR))]])
S=16
def mask():
    big=np.zeros((560*S,210*S),np.uint8)
    for p in P: cv2.fillPoly(big,[np.round((p/3+[10,20])*S).astype(np.int32)],255)
    big=cv2.dilate(big,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))  # +0.3 px: no thin rim of the old view
    m=np.zeros((1280,720),np.uint8); m[360:920,0:210]=cv2.resize(big,(210,560),interpolation=cv2.INTER_AREA); return m
if __name__=='__main__':
    m=mask(); cv2.imwrite('glass_mask_v2.png',m); print((m>127).sum())
    B='/mnt/user-data/uploads/pet-benchmark/out/exp/e4b_raw_v2/mikki_room_v2_2_4/'
    al=m[...,None]/255.
    o=[]
    for f,c in(('bg_day.png',(60,45,40)),('bg_night.png',(200,190,180)),('bg_evening.png',(60,45,40))):
        i=cv2.imread(B+f); k=(i*(1-al)+np.array(c)*al).astype(np.uint8)
        o.append(cv2.resize(k[375:905,5:215],None,fx=3.2,fy=3.2,interpolation=cv2.INTER_CUBIC))
    cv2.imwrite('v.png',np.hstack(o))
