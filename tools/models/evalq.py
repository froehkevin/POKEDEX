import json,glob,random,numpy as np,onnxruntime as ort,sys
from PIL import Image,ImageFilter,ImageEnhance
M='/tmp/msrc/models/src/'
D=json.load(open('/home/user/site/pokedex.json'));byid={p['id']:p for p in D}
ids=json.load(open(M+'txt_meta.json'))['ids'];num=np.array([byid[i]['numero_national'] for i in ids])
TX=np.load(M+'txt.npy');TX/=np.linalg.norm(TX,axis=1,keepdims=True)
random.seed(3)
def bg(S):
    a=np.zeros((S,S,3),np.uint8);c1=np.array([random.randint(0,255) for _ in range(3)]);c2=np.array([random.randint(0,255) for _ in range(3)])
    t=np.linspace(0,1,S)[:,None,None];a[:]=(c1*(1-t)+c2*t);a=np.clip(a+np.random.randint(-25,25,a.shape),0,255).astype(np.uint8);return Image.fromarray(a)
Q=[]
for f in sorted(glob.glob('/home/user/eval/home/*.png')):
    i=int(f.split('/')[-1][:-4]);im=Image.open(f).convert('RGBA');S=600;b=bg(S);k=random.uniform(.45,.9)*S/max(im.size);im=im.resize((int(im.width*k),int(im.height*k)))
    b.paste(im,(random.randint(0,S-im.width),random.randint(0,S-im.height)),im);b=b.rotate(random.uniform(-12,12),fillcolor=(128,128,128)).filter(ImageFilter.GaussianBlur(random.uniform(0,1.5)))
    b=ImageEnhance.Brightness(b).enhance(random.uniform(.7,1.2));Q.append((i,b))
def prep(img,mode,S=256):
    w,h=img.size
    if mode=='full':
        k=S/max(w,h);c=Image.new('RGB',(S,S),(255,255,255));r=img.resize((round(w*k),round(h*k)),Image.BILINEAR);c.paste(r,((S-r.width)//2,(S-r.height)//2));img=c
    else:
        s=min(w,h)*(0.7 if mode=='zoom' else 1);img=img.crop(((w-s)/2,(h-s)/2,(w+s)/2,(h+s)/2)).resize((S,S),Image.BILINEAR)
    return (np.asarray(img,np.float32)/255).transpose(2,0,1)[None]
for v in sys.argv[1:]:
    s=ort.InferenceSession(M+v);G=np.load(f'/home/user/eval/img_{v}.npy')
    embs=[]
    for i,img in Q:
        es=[]
        for m in ['center','full','zoom']:
            e=s.run(['image_embeds'],{'pixel_values':prep(img,m)})[0][0];es.append(e/np.linalg.norm(e))
        embs.append(es)
    for w in [0]:
        for agg in ['center','max']:
            t1=t3=0
            for (i,_),es in zip(Q,embs):
                sc=[e@G.T+w*(e@TX.T) for e in es]
                sc=sc[0] if agg=='center' else np.max(sc,axis=0)
                o=np.argsort(-sc);top=[];
                for j in o:
                    if num[j] not in top: top.append(num[j])
                    if len(top)==3:break
                t1+=top[0]==byid[i]['numero_national'];t3+=byid[i]['numero_national'] in top
            print(v,'w',w,agg,'top1 %.2f top3 %.2f'%(t1/len(Q),t3/len(Q)))
# calibration
G=np.load('/home/user/eval/img_vision_model_fp16.onnx.npy')
for T in [30,50,80,120]:
    rows=[]
    for (i,_),es in zip(Q,embs):
        sc=np.max([e@G.T for e in es],axis=0);o=np.argsort(-sc)[:10];ex=np.exp((sc[o]-sc[o[0]])*T);pr=ex/ex.sum()
        agg={}
        for j,p in zip(o,pr): agg[num[j]]=agg.get(num[j],0)+p
        best=max(agg,key=agg.get);rows.append((agg[best],best==byid[i]['numero_national']))
    for th in [.4,.6,.8]:
        sel=[c for p,c in rows if p>=th]; print('T',T,'th',th,'couverture %.2f précision %.3f'%(len(sel)/len(rows),sum(sel)/max(1,len(sel))))
