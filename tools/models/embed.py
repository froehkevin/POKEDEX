import json,sys,numpy as np,onnxruntime as ort
from PIL import Image
M='/tmp/msrc/models/src/'
D=json.load(open('/home/user/site/pokedex.json')); ids=json.load(open(M+'txt_meta.json'))['ids']
def prep(img,S=256):
    w,h=img.size;k=S/min(w,h);img=img.resize((max(S,round(w*k)),max(S,round(h*k))),Image.BILINEAR)
    w,h=img.size;l=(w-S)//2;t=(h-S)//2;img=img.crop((l,t,l+S,t+S))
    return (np.asarray(img,np.float32)/255).transpose(2,0,1)[None]
def gallery(i):
    im=Image.open(f'/home/user/dl/{i}.png').convert('RGBA');W=max(im.size);c=Image.new('RGB',(int(W*1.1),)*2,(255,255,255));bg=Image.new('RGBA',im.size,(255,255,255,255));bg.alpha_composite(im);c.paste(bg.convert('RGB'),((c.width-im.width)//2,(c.height-im.height)//2));return c
for v in sys.argv[1:]:
    s=ort.InferenceSession(M+v);inp=s.get_inputs()[0].name;on=[o.name for o in s.get_outputs()];o=next((x for x in on if 'embed' in x),on[0])
    E=[]
    for i in ids:
        x=prep(gallery(i));
        
        e=s.run([o],{inp:x})[0][0].astype(np.float32);E.append(e/np.linalg.norm(e))
    np.save(f'/home/user/eval/img_{v}.npy',np.stack(E));print(v,inp,o,len(E))
