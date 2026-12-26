"""Aquarium preview v3: 30 s, 1080x2400, 30 fps, seamless loop. No paid calls.

Usage: python scripts/aquarium/07-preview-v3.py [out.mp4]
       python scripts/aquarium/07-preview-v3.py stills.jpg 0.5,5,17.5   (frames at these seconds)

Differences from 06-preview.py: clip frame is taken from time (24 fps), not from the
output frame number; paths are periodic splines with depth (scale + water tint); the fish
swims up to the glass at ~17 s; turns are a 0.6 s squash (placeholder for real turn clips);
contact shadow under the axolotl; moving water surface; bubbles stop at the water line.
"""
import math, os, shutil, subprocess, sys, time
from pathlib import Path
import cv2
import numpy as np
cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parents[2]
_ff=ROOT/'node_modules'/'ffmpeg-static'/'ffmpeg.exe'
FFMPEG=str(_ff) if _ff.exists() else shutil.which('ffmpeg')
P=str(ROOT/'out'/'aquarium-proto')+'/'
class PeriodicSpline:
    """Cubic spline through (t, values) with t[0] and t[-1] being the same point."""
    def __init__(self,t,y):
        self.t=np.asarray(t,float);self.y=np.asarray(y,float);n=len(t)-1;h=np.diff(self.t);A=np.zeros((n,n));R=np.zeros((n,self.y.shape[1]));d=np.diff(self.y,axis=0)/h[:,None]
        for i in range(n):
            A[i,(i-1)%n]+=h[i-1];A[i,i]+=2*(h[i-1]+h[i]);A[i,(i+1)%n]+=h[i];R[i]=6*(d[i]-d[i-1])
        m=np.linalg.solve(A,R);self.m=np.vstack([m,m[:1]]);self.h=h
    def __call__(self,x,nu=0):
        x=np.asarray(x,float);i=np.clip(np.searchsorted(self.t,x,side='right')-1,0,len(self.h)-1);h=self.h[i][...,None];b=(x-self.t[i])[...,None];a=h-b;m0,m1,y0,y1=self.m[i],self.m[i+1],self.y[i],self.y[i+1]
        if nu==0: return m0*a**3/(6*h)+m1*b**3/(6*h)+(y0/h-m0*h/6)*a+(y1/h-m1*h/6)*b
        return -m0*a**2/(2*h)+m1*b**2/(2*h)+(y1-y0)/h-(m1-m0)*h/6
W,H,FPS,DUR=1080,2400,30,30.0
N=int(FPS*DUR); OUT=sys.argv[1] if len(sys.argv)>1 else P+'preview/aquarium_layered_v3.mp4'; ONLY=[int(float(x)*FPS) for x in sys.argv[2].split(',')] if len(sys.argv)>2 else None
def sprite(k,grade):
    p=subprocess.run([FFMPEG,'-v','error','-c:v','libvpx-vp9','-i',P+f'matte/{k}.webm','-f','rawvideo','-pix_fmt','bgra','-'],stdout=subprocess.PIPE)
    f=np.frombuffer(p.stdout,np.uint8).reshape(-1,1280,720,4)
    x0,y0,w,h=80,400,570,470
    out=[]
    for i in range(120):
        c=f[i,y0:y0+h,x0:x0+w]; a=c[...,3]
        g=cv2.LUT(c[...,:3].copy(),grade)
        pm=cv2.multiply(g,cv2.merge([a,a,a]),scale=1/255.)
        out.append(cv2.merge([pm,a]))
    return out
def lut(b,g,r): 
    x=np.arange(256,dtype=np.float32); return np.clip(np.stack([x*b,x*g,x*r],-1),0,255).astype(np.uint8)[None]
G=lut(1.02,.97,.88)
S={k:sprite(k,G) for k in('fish','turtle')}; S['axolotl']=sprite('axolotl',lut(.98,.93,.90))
bg=cv2.imread(P+'split/tank_background.png');fg=cv2.imread(P+'split/tank_foreground.png',-1);tank=cv2.imread(str(ROOT/'inputs'/'aquarium'/'tank.jpeg'))
nw=round(bg.shape[1]*H/bg.shape[0]);off=(nw-W)//2
fgr=cv2.resize(fg,(nw,H),interpolation=cv2.INTER_AREA)[:,off:off+W].copy()
base=cv2.resize(tank,(nw,H),interpolation=cv2.INTER_AREA)[:,off:off+W].copy()
FA=fgr[...,3]
# contact shadow under the axolotl (static)
AX,AY,AW=858,1372,300
sh=np.zeros((H,W),np.uint8); cv2.ellipse(sh,(AX-20,AY-14),(112,17),0,0,360,150,-1); sh=cv2.GaussianBlur(sh,(0,0),13)
base=cv2.multiply(base,cv2.merge([255-sh]*3),scale=1/255.)
# paths: t,x,y,scale (periodic)
fish=np.array([[0,700,985,.86],[4,410,1010,.90],[7.2,275,1085,.92],[11,440,1090,.98],[14,520,1010,1.15],[16.6,560,905,1.85],[18.6,574,900,1.88],[21.6,640,890,1.10],[24,770,850,.92],[26.5,825,900,.86],[30,700,985,.86]])
turt=np.array([[0,520,700,.86],[5,705,620,.80],[9,815,665,.82],[14,540,625,.80],[18,285,600,.82],[21.4,205,690,.88],[24.5,300,800,.94],[27,410,785,.92],[30,520,700,.86]])
fs=PeriodicSpline(fish[:,0],fish[:,1:]);ts=PeriodicSpline(turt[:,0],turt[:,1:])
T=np.arange(N)/FPS
def facing(sp):   # +1 right, -1 left; smooth 0.6 s turn, periodic
    v=sp(T,1)[:,0]; s=np.zeros(N); cur=np.sign(v[np.argmax(np.abs(v))]); st=int(np.argmax(np.abs(v)))
    for j in range(N):
        i=(st+j)%N
        if abs(v[i])>6: cur=np.sign(v[i])
        s[i]=cur
    k=int(.6*FPS); w=np.hanning(k+2)[1:-1]; w/=w.sum()
    return np.convolve(np.concatenate([s[-k:],s,s[:k]]),w,'same')[k:-k]
Ff,Ft=facing(fs),facing(ts)
WATER=(118,98,40)
def put(dst,spr,cx,cy,w,face,tilt,fog,front=False,anchor='c'):
    k=w/470.; h0,w0=spr.shape[:2]
    sm=cv2.resize(spr,(max(2,round(w0*k)),max(2,round(h0*k))),interpolation=cv2.INTER_AREA if k<1 else cv2.INTER_CUBIC)
    sx=-face; sx=math.copysign(max(abs(sx),.12),sx if sx else 1)
    h1,w1=sm.shape[:2]; R=int(math.hypot(h1,w1)/2)+3
    c,s=math.cos(tilt),math.sin(tilt)
    fx,fy=cx-math.floor(cx),cy-math.floor(cy)
    M=np.float32([[c*sx,-s,R+fx-(c*sx*w1/2-s*h1/2)],[s*sx,c,R+fy-(s*sx*w1/2+c*h1/2)]])
    p=cv2.warpAffine(sm,M,(2*R,2*R),flags=cv2.INTER_LINEAR)
    x0,y0=int(math.floor(cx))-R,int(math.floor(cy))-R
    X0,Y0,X1,Y1=max(0,x0),max(0,y0),min(W,x0+2*R),min(H,y0+2*R)
    p=p[Y0-y0:Y1-y0,X0-x0:X1-x0]; a=cv2.merge([p[...,3]]*3); pm=p[...,:3]
    if fog>0: pm=cv2.addWeighted(pm,1-fog,cv2.multiply(a,np.full_like(a,WATER),scale=1/255.),fog,0)
    d=dst[Y0:Y1,X0:X1]
    r=cv2.add(cv2.multiply(d,255-a,scale=1/255.),pm)
    if not front:
        f=fgr[Y0:Y1,X0:X1]; fa=cv2.merge([f[...,3]]*3)
        if fa.any(): r=cv2.add(cv2.multiply(r,255-fa,scale=1/255.),cv2.multiply(base[Y0:Y1,X0:X1],fa,scale=1/255.))
    dst[Y0:Y1,X0:X1]=r
# water surface wobble (top), rays, bubbles
TH=452; yy,xx=np.mgrid[0:TH,0:W].astype(np.float32); fade=np.clip((TH-yy)/90,0,1)
qx,qy=np.meshgrid(np.linspace(0,1,68,dtype=np.float32),np.linspace(0,1,150,dtype=np.float32))
rng=np.random.default_rng(5)
B=[(730+rng.uniform(-22,22),2010,rng.integers(3,8),rng.integers(2,4),rng.uniform(0,1),rng.uniform(0,6.28),rng.uniform(6,16)) for _ in range(9)]+[(rng.uniform(90,990),rng.uniform(1300,1900),rng.integers(3,7),rng.integers(1,3),rng.uniform(0,1),rng.uniform(0,6.28),rng.uniform(5,14)) for _ in range(9)]
def bubble(r):
    s=8;R=(r+3)*s;im=np.zeros((2*R,2*R),np.uint8);cv2.circle(im,(R,R),r*s,46,-1);cv2.circle(im,(R,R),r*s,190,int(1.1*s),cv2.LINE_AA);cv2.circle(im,(R-r*s//3,R-r*s//3),max(2,int(r*s*.2)),255,-1,cv2.LINE_AA)
    return cv2.resize(im,(2*(r+3),2*(r+3)),interpolation=cv2.INTER_AREA)
BS={r:bubble(r) for r in range(3,9)}
def frame(i):
    t=i/FPS; ph=2*math.pi*t/DUR; f=base.copy()
    dx=fade*(4.5*np.sin(yy/21+ph*9)+3*np.sin(xx/75+yy/37-ph*7)); dy=fade*(3.2*np.sin(xx/58+ph*8)+1.8*np.sin(yy/16-ph*11))
    f[:TH]=cv2.remap(base[:TH+8],xx+dx,np.clip(yy+dy,0,TH+7),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    u=qx+.32*(qy-.18); ray=np.zeros_like(u)
    for k in range(4): ray+=np.exp(-((u-(.22+.17*k+.03*math.sin(ph*2+k*1.7)))**2)/(2*(.03+.008*k)**2))*(.75+.25*math.sin(ph*(3+k)+k))
    amp=ray*np.clip((qy-.18)*14,0,1)*np.clip(1-(qy-.18)/.5,0,1)**1.4*30
    f=cv2.add(f,cv2.resize(np.clip(np.stack([amp,amp*.95,amp*.75],-1),0,255).astype(np.uint8),(W,H),interpolation=cv2.INTER_LINEAR))
    for x,y0,r,k,p0,q,a in B:
        u=(p0+k*t/DUR)%1; top=TH+8; y=y0-(y0-top)*u; x1=x+a*math.sin(q+ph*k*5); al=min(1,u*12,(1-u)*14)*.8
        s=BS[int(r)];h=s.shape[0];X,Y=int(x1-h/2),int(y-h/2); m=cv2.merge([(s*al).astype(np.uint8)]*3); d=f[Y:Y+h,X:X+h]; f[Y:Y+h,X:X+h]=cv2.add(cv2.multiply(d,255-m,scale=1/255.),cv2.multiply(m,np.full_like(m,(255,248,228)),scale=1/255.))
    c=int(t*24)%120
    X,Y,s=ts(t); v=ts(t,1); put(f,S['turtle'][c],X,Y+7*math.sin(ph*10),350*s,Ft[i],float(np.clip(v[1]/420,-.16,.16))*np.sign(Ft[i] or 1),float(np.clip((1-s)*1.1,0,.24)))
    X,Y,s=fs(t); v=fs(t,1); put(f,S['fish'][(c+30)%120],X,Y+5*math.sin(ph*13),290*s,Ff[i],float(np.clip(v[1]/500,-.18,.18))*np.sign(Ff[i] or 1),float(np.clip((1-s)*1.1,0,.2)),front=s>1.3)
    a=S['axolotl'][(c+60)%120]; k=AW/470.
    put(f,a,AX,AY-(449-235)*k,AW,-1,0,0,front=True)
    return f
if ONLY:
    cv2.imwrite(OUT,np.hstack([cv2.resize(frame(i),(540,1200),interpolation=cv2.INTER_AREA) for i in ONLY])); sys.exit()
pr=subprocess.Popen([FFMPEG,'-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',OUT],stdin=subprocess.PIPE)
t0=time.time()
for i in range(N): pr.stdin.write(frame(i).tobytes())
pr.stdin.close();print(pr.wait(),round(time.time()-t0,1),'s')
