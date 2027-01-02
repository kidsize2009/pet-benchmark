from jag import *
from scipy.optimize import minimize
CX,HW,Y0,HH=216.5,154.5,1118.0,66.5
_K=np.array([(56,1128),(60,1136),(66,1144),(72,1151),(84,1160),(96,1166),(108,1170.5),(120,1174),(130,1176),(150,1180),(170,1182.5),(190,1184),(210,1184.5),(230,1184),(250,1182.5),(270,1180),(290,1175.5),(310,1168.5),(330,1161),(350,1151),(370,1126)],np.float32)
from scipy.interpolate import PchipInterpolator
_YB=PchipInterpolator(_K[:,0],_K[:,1],extrapolate=True)
def yb(x): return _YB(np.clip(x,56,370)).astype(np.float32)
def fit(C,Pl,ys,verbose=True,x0=76,x1=344,init=None):
    """d(x): how far the plate stripes must move to continue the stripes above the seam"""
    w=np.array([-.3,.1,1.],np.float32); f=lambda im,a,b:(im[a:b]@w).mean(0)
    top=f(C,ys-7,ys-3); bot=f(Pl,ys+2,ys+6)
    def nrm(v):
        g=lambda q:cv2.GaussianBlur(q[None].astype(np.float32),(0,0),12)[0]
        t=v-g(v); return t/(np.sqrt(g(t*t))+1)
    a=nrm(top);b=nrm(bot);X=np.arange(720); xs=np.arange(x0,x1); ds=np.arange(-9,9.01,.5)
    E=np.stack([(np.interp(xs,X,a)-np.interp(xs+d,X,b))**2 for d in ds],1).astype(np.float32)
    E=cv2.GaussianBlur(E,(1,31),sigmaX=.01,sigmaY=5)+.002*ds[None]**2
    pen=(ds[:,None]-ds[None])**2*1.2
    n=len(xs); cst=E[0].copy(); bk=np.zeros((n,len(ds)),int)
    for i in range(1,n):
        t=cst[None]+pen; bk[i]=t.argmin(1); cst=t.min(1)+E[i]
    j=int(cst.argmin()); out=np.zeros(n)
    for i in range(n-1,-1,-1):
        out[i]=ds[j]; j=bk[i][j]
    out=cv2.GaussianBlur(np.pad(out,40,'edge')[None].astype(np.float32),(0,0),7)[0][40:-40]
    if verbose: print('d',out[::20].round(1),'res',round(float(E.min(1).mean()),3))
    return np.interp(X,xs,out).astype(np.float32)
def side(C,Pl,ys,co):
    """clean cushion front below the seam"""
    yy,xx=np.mgrid[ys-3:1190,60:375].astype(np.float32); d=co[60:375][None].repeat(1190-ys+3,0)
    b0=yb(xx); b1=yb(xx+d); mx=xx+d; my=(b1-(b0-yy)).astype(np.float32)
    S=cv2.remap(Pl.astype(np.float32),mx.astype(np.float32),my,cv2.INTER_CUBIC)
    inside=np.clip((b0-yy-0.8)/2.2,0,1)*np.clip((yy-(ys-2.5))/1.5,0,1)
    O=C.astype(np.float32).copy(); r=O[ys-3:1190,60:375]; r[:]=r*(1-inside[...,None])+S*inside[...,None]
    return O
if __name__=='__main__':
    rows=[]
    for k,pn in(('MK-S-25__day','bg_day.png'),('MK-S-35__night','bg_night.png'),('MK-G-11__day','bg_day.png')):
        c=full(k,20).astype(np.float32); p=cv2.imread(P+pn).astype(np.float32)
        ys=1155
        co=fit(c,p,ys); o=side(c,p,ys,co)
        q=[cv2.resize(np.clip(im[1080:1190,40:395],0,255).astype(np.uint8),None,fx=3.4,fy=3.4,interpolation=cv2.INTER_CUBIC) for im in(c,o)]
        rows.append(np.hstack(q))
    J=np.vstack(rows); cv2.imwrite('jagfix.jpg',np.clip(((J/255.)**.8)*255,0,255),[1,90])
