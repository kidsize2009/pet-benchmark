from joins import *
ids=['MK-S-49','MK-H-06','MK-H-05','MK-S-25','MK-S-26','MK-S-27','MK-S-28','MK-S-29','MK-S-30','MK-G-09','MK-G-10','MK-G-11','MK-S-63','MK-S-63_3f','MK-S-60_v2','MK-S-60_v2_fal','MK-S-50b','MK-S-50b_fal','MK-S-50_fal']
for ph in sys.argv[1].split(','):
    C={}
    for k,(b,c) in M.items():
        if k.endswith('__'+ph): C[k.split('__')[0]]=(os.path.basename(c['file']),c['poseStart'],c['poseEnd'])
    E={}
    def ends(n,old):
        if (n,old) not in E:
            f,N=full(n,old); E[n,old]=(f(0),f(N-1))
        return E[n,old]
    mx=lambda a,b:float(cv2.GaussianBlur(np.abs(a-b).mean(2),(0,0),2).max())
    for i in ids:
        if i not in C: continue
        f,s,e=C[i]; w=[]
        for j in [j for j,(g,a,b) in C.items() if a==e]: w.append((mx(ends(f,0)[1],ends(C[j][0],0)[0]),'>'+j,mx(ends(f,1)[1],ends(C[j][0],1)[0])))
        for j in [j for j,(g,a,b) in C.items() if b==s]: w.append((mx(ends(C[j][0],0)[1],ends(f,0)[0]),j+'>',mx(ends(C[j][0],1)[1],ends(f,1)[0])))
        w.sort(reverse=True); g=max(w,key=lambda q:q[0]-q[2]); print(ph,i,s,'->',e,'worst new',round(w[0][0],1),w[0][1],'| worst old',round(max(x[2] for x in w),1),'| most added',round(g[0]-g[2],1),g[1],flush=True)
