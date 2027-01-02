"""joins of every repaired clip with everything that may stand before or after it, new files against old ones"""
import joins,os,sys,cv2,numpy as np
from joins import M,full
RO='/home/claude/pb/build/room/out/'
import joins as J
J.EX=RO; J.PK='/nowhere/'; J.FX='/nowhere/'
done=set(os.listdir(RO)); ALIAS={'lying':['lying','night_lying'],'night_lying':['lying','night_lying'],'sleeping':['sleeping','night_sleeping']}
mx=lambda a,b:float(cv2.GaussianBlur(np.abs(a-b).mean(2),(0,0),2).max())
for ph in sys.argv[1].split(','):
    C={k.split('__')[0]:(os.path.basename(c['file']),c['poseStart'],c['poseEnd']) for k,(b,c) in M.items() if k.endswith('__'+ph)}; E={}
    def ends(n,old):
        if (n,old) not in E: f,N=full(n,old); E[n,old]=(f(0),f(N-1))
        return E[n,old]
    for i,(f,s,e) in C.items():
        if f not in done: continue
        w=[]
        for j,(g,a,b) in C.items():
            if a==e and e!='empty': w.append((mx(ends(f,0)[1],ends(g,0)[0]),'>'+j,mx(ends(f,1)[1],ends(g,1)[0])))
            if b==s and s!='empty': w.append((mx(ends(g,0)[1],ends(f,0)[0]),j+'>',mx(ends(g,1)[1],ends(f,1)[0])))
        if not w: continue
        g=max(w,key=lambda q:q[0]-q[2]); m=max(w); print(ph,i,s,'->',e,'worst new',round(m[0],1),m[1],'| worst old',round(max(x[2] for x in w),1),'| most added',round(g[0]-g[2],1),g[1],flush=True)
