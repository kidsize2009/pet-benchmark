import sys
from lib import *; from cfall import dec
P=R+'mikkibase/src/main/assets/packs/mikki_room_v2/'; pl=cv2.imread(P+'bg_day.png')
def day(k):
    b,c=M[k+'__day']; v=dec(b+c['file']); x0,y0,x1,y1=c['patch']['rect'] if 'patch' in c else (0,0,720,1280); f=np.repeat(pl[None],len(v),0); f[:,y0:y1,x0:x1]=v; return f
