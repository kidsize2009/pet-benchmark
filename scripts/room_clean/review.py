from joins import *
from PIL import Image,ImageDraw,ImageFont
import glob
fp=[f for f in glob.glob('/usr/share/fonts/**/*.ttf',recursive=True) if 'DejaVuSans-Bold' in f or 'LiberationSans-Bold.ttf' in f or 'NotoSans-Bold' in f][0]
F1=ImageFont.truetype(fp,40); F2=ImageFont.truetype(fp,46)
def label(t,w,h,fnt,bg,fg):
    im=Image.new('RGB',(w,h),bg); d=ImageDraw.Draw(im); b=d.textbbox((0,0),t,font=fnt); d.text(((w-b[2])/2,(h-b[3]-b[1])/2),t,font=fnt,fill=fg); return np.array(im)[...,::-1]
def seg(title,name,box,pipe,rep=1,gamma=1.0,rng=None):
    (fo,n),(fn,_)=full(name,True),full(name); x0,y0,x1,y1=box; W=1080; H=int(1080*(y1-y0)/(x1-x0)); H=min(H,850); H-=H%2
    T=label(title,1080,90,F2,(20,20,24),(255,255,255)); A=label('БЫЛО',1080,60,F1,(90,40,40),(255,255,255)); B=label('СТАЛО',1080,60,F1,(35,85,50),(255,255,255))
    lut=(np.power(np.arange(256)/255.,gamma)*255).astype(np.uint8)
    a,b=rng or (0,n)
    for _ in range(rep):
        for t in range(a,b):
            q=[cv2.LUT(cv2.resize(np.clip(f(t)[y0:y1,x0:x1],0,255).astype(np.uint8),(W,H),interpolation=cv2.INTER_CUBIC),lut) for f in(fo,fn)]
            fr=np.vstack([T,A,q[0],B,q[1]]); c=np.zeros((1920,1080,3),np.uint8); y=(1920-fr.shape[0])//2; c[y:y+fr.shape[0]]=fr; pipe.write(c.tobytes())
if __name__=='__main__':
    out=sys.argv[1]
    p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','24','-i','-','-c:v','libx264','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',out],stdin=subprocess.PIPE)
    seg('1. Ложится у двери','MK-S-69_b.mp4',(370,790,720,1060),p.stdin)
    seg('2. Сворачивается ночью','MK-S-67_a.mp4',(30,905,440,1195),p.stdin,gamma=.8)
    seg('3. Спит клубком','MK-S-59_v4a.mp4',(30,905,440,1195),p.stdin,gamma=.8)
    seg('4. Идёт на солнце (утро)','MK-S-68_a__morning.mp4',(40,830,720,1270),p.stdin)
    seg('5. Лежанка: полоски (день)','MK-S-26.mp4',(40,980,400,1210),p.stdin,rng=(40,121))
    p.stdin.close(); print(p.wait())
