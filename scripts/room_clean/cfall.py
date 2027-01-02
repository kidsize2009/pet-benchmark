from lib import *; from cushion_fix import fix
import os
OUT='/home/claude/pb/build/fix138/'; os.makedirs(OUT,exist_ok=True)
def dec(p):
    w,h=probe(p); r=subprocess.run(['ffmpeg','-v','error','-i',p,'-vf','scale=in_range=tv:out_range=pc:in_color_matrix=bt709:out_color_matrix=bt709:flags=bicubic+accurate_rnd+full_chroma_int,format=bgr24','-f','rawvideo','-'],capture_output=True).stdout
    return np.frombuffer(r,np.uint8).reshape(-1,h,w,3)
def enc(V,out,crf):
    h,w=V.shape[1:3]
    p=subprocess.run(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r','24','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,format=yuv420p','-c:v','libx264','-preset','slow','-crf',str(crf),'-g','9999','-sc_threshold','0','-pix_fmt','yuv420p','-x264-params','chroma-qp-offset=-9:aq-mode=3','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv','-movflags','+faststart','-an',out],input=V.tobytes(),capture_output=True)
    assert p.returncode==0,p.stderr[-300:]
if __name__=='__main__':
    S={'MK-S-25':1155,'MK-S-26':1155,'MK-S-27':1155,'MK-G-09':1155,'MK-G-10':1155,'MK-G-11':1156,'MK-S-28':1156,'MK-S-29':1156,'MK-S-30':1156,'MK-S-35':1163,'MK-S-36':1163}
    done=set()
    for k,(b,c) in M.items():
        s=k.split('__')[0]
        if s not in S or c['file'] in done: continue
        done.add(c['file']); p=b+c['file']; v=dec(p); x0,y0=c['patch']['rect'][:2] if 'patch' in c else (0,0)
        o,D,w=fix(v,x0,y0,S[s],log=lambda t:print(k,c['file'],t,end=' '))
        q=OUT+os.path.basename(p); enc(o,q,20); o2=dec(q); assert len(o2)==len(v)
        dd=np.abs(o2.astype(np.int16)-o).mean(); print('size',os.path.getsize(p)//1024,'->',os.path.getsize(q)//1024,'recode err',round(float(dd),2),flush=True)
