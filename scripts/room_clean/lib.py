import cv2,numpy as np,json,subprocess
R='/home/claude/pa/'
M={}
for p,f in(('mikkibase','manifest.json'),('mikkiplus','manifest_plus.json')):
    b=R+f'{p}/src/main/assets/packs/mikki_room_v2/'
    for c in json.load(open(b+f))['clips']: M[c['id']]=(b,c)
def probe(p):
    o=subprocess.run(['ffprobe','-v','error','-select_streams','v','-show_entries','stream=width,height','-of','csv=p=0',p],capture_output=True,text=True).stdout.strip().split(',')
    return int(o[0]),int(o[1])
def load(p,pix='bgr24'):
    w,h=probe(p); r=subprocess.run(['ffmpeg','-v','error','-i',p,'-f','rawvideo','-pix_fmt',pix,'-'],capture_output=True).stdout
    return np.frombuffer(r,np.uint8).reshape(-1,h,w,3)
def clip(i):
    b,c=M[i]; v=load(b+c['file']); x0,y0,x1,y1=c['patch']['rect']
    pl=cv2.imread(R+'mikkibase/src/main/assets/packs/mikki_room_v2/'+c['patch']['plate'])
    return v,pl,(x0,y0,x1,y1),c
