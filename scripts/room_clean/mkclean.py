import sys; sys.path.insert(0,'/home/claude/ph')
import numpy as np,cv2,subprocess,json
CD='out/retakes-0138/clean/'; PL='out/exp/e4b_raw_v2/mikki_room_v2_2_4/bg_%s.png'
def write(k,ph,rect):
    o=np.load(f'build/clean/{k}_out.npy' if not k.startswith(('MK-S-67','MK-S-69')) else f'build/clean/{k[5:7]}_out.npy'); p=cv2.imread(PL%ph); x0,y0,x1,y1=rect
    pr=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','720x1280','-r','24','-i','-','-vf','scale=in_range=pc:out_range=tv:out_color_matrix=smpte170m:flags=bicubic+accurate_rnd+full_chroma_int,format=yuv444p','-c:v','libx264','-preset','veryfast','-crf','6','-colorspace','smpte170m','-color_primaries','smpte170m','-color_trc','smpte170m','-color_range','tv','-an',CD+k+'.mp4'],stdin=subprocess.PIPE)
    for f in o: q=p.copy(); q[y0:y1,x0:x1]=f; pr.stdin.write(q.tobytes())
    pr.stdin.close(); assert pr.wait()==0; print(k,len(o))
def anchor(src,dst,k,ph,rect):
    a=cv2.imread(PL%ph); x0,y0,x1,y1=rect; a[y0:y1,x0:x1]=np.clip(np.rint(np.load(f'build/clean/{k}_an.npy')),0,255); cv2.imwrite('out/retakes-0138/anchors/'+dst,a)
if __name__=='__main__':
    for x in sys.argv[1:]:
        if x=='69': write('MK-S-69_b','day',(340,700,720,1280))
        if x=='67':
            write('MK-S-67_a','night',(0,786,480,1280))
            from cushion_fix import fix
            c=cv2.resize(cv2.imread('out/base-pack/b4/canon/night_rest.png'),(720,1280),interpolation=cv2.INTER_LINEAR); f=fix(np.repeat(c[None],5,0),0,0,1163,log=print)[0][2]; cv2.imwrite('out/retakes-0138/anchors/night_rest_straight.png',f)
        if x=='64':
            for k in('MK-S-64_v5a','MK-S-64_v5b'): __import__('os').path.exists(f'build/clean/{k}_out.npy') and write(k,'day',(340,760,720,1280))
            anchor(None,'MK-S-64_clean.png','MK-S-64_v5a','day',(340,760,720,1280))
        if x=='59':
            for k in('MK-S-59_v4a','MK-S-59_v4b'): __import__('os').path.exists(f'build/clean/{k}_out.npy') and write(k,'night',(0,786,480,1280))
            anchor(None,'MK-S-59_clean.png','MK-S-59_v4a','night',(0,786,480,1280))
        if x=='68': write('MK-S-68_a','day',(0,760,720,1280))
