from lib import *; from cfall import dec
import os,sys
PK='/home/claude/pb/build/pack_0138c/clips/'; FX='/home/claude/pb/build/fix138/'; EX='/home/claude/pb/build/edge/out/'; P=R+'mikkibase/src/main/assets/packs/mikki_room_v2/'
byf={}
for k,(b,c) in M.items(): byf.setdefault(os.path.basename(c['file']),(b,c))
def full(name,old=False):
    b,c=byf[name]; f=b+c['file'] if old else EX+name if os.path.exists(EX+name) else PK+name if os.path.exists(PK+name) else FX+name if os.path.exists(FX+name) else b+c['file']
    ph='night' if c['phase']=='night' else 'morning' if '__morning' in name else 'evening' if '__evening' in name else 'day'
    pl=cv2.imread(P+f'bg_{ph}.png').astype(np.float32); v=dec(f); x0,y0,x1,y1=c['patch']['rect'] if 'patch' in c else (0,0,720,1280); h,w=y1-y0,x1-x0
    X=np.arange(w,dtype=np.float32);Y=np.arange(h,dtype=np.float32); a=np.ones((h,w),np.float32); cl=lambda t:np.clip(t/32,0,1)
    if x0>0:a*=cl(X)[None]
    if x1<720:a*=cl(w-1-X)[None]
    if y0>0:a*=cl(Y)[:,None]
    if y1<1280:a*=cl(h-1-Y)[:,None]
    def at(i):
        o=pl.copy(); o[y0:y1,x0:x1]=o[y0:y1,x0:x1]*(1-a[...,None])+v[i]*a[...,None]; return o
    return at,len(v)
if __name__=='__main__':
  for a,b in [('MK-S-35.mp4','MK-S-35.mp4'),('MK-S-36.mp4','MK-S-35.mp4'),('MK-S-35.mp4','MK-S-67_a.mp4'),('MK-S-67_a.mp4','MK-S-59_v4a.mp4'),('MK-S-59_v4a.mp4','MK-S-59_v4a.mp4'),('MK-S-59_v4a.mp4','MK-S-59_v4b.mp4'),('MK-S-59_v4b.mp4','MK-S-59_v4b.mp4'),('MK-S-43.mp4','MK-S-69_b.mp4'),('MK-S-69_b.mp4','MK-S-64_v5a.mp4'),('MK-S-64_v5a.mp4','MK-S-64_v5a.mp4'),('MK-S-64_v5a.mp4','MK-S-64_v5b.mp4'),('MK-S-69_b__evening.mp4','MK-S-64_v5a__evening.mp4'),('MK-S-69_b__morning.mp4','MK-S-64_v5a__morning.mp4'),('MK-S-01__morning.mp4','MK-S-68_a__morning.mp4'),('MK-S-68_a__morning.mp4','MK-S-61_v5a__morning.mp4'),('MK-S-26.mp4','MK-S-25.mp4'),('MK-S-25.mp4','MK-S-27.mp4'),('MK-S-25.mp4','MK-G-09.mp4'),('MK-S-29.mp4','MK-S-28.mp4'),('MK-S-28.mp4','MK-S-30.mp4'),('MK-S-28.mp4','MK-G-11.mp4')]:
      try: (fa,na),(fb,nb)=full(a),full(b)
      except KeyError as e: print('no',e); continue
      d=np.abs(fa(na-1)-fb(0)); g=cv2.GaussianBlur(d.mean(2),(0,0),2); print(a,'->',b,'mean',round(float(d.mean()),2),'max blurred',round(float(g.max()),1),'at',np.unravel_index(g.argmax(),g.shape)[::-1])
