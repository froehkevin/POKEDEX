"""Prépare la reconnaissance locale : télécharge un modèle CLIP (ONNX) et calcule
les empreintes des artworks officiels + des noms. Lancé par .github/workflows/models.yml."""
import json, os, io, sys, urllib.request, numpy as np
from PIL import Image
from huggingface_hub import list_repo_files, hf_hub_download
import onnxruntime as ort

OUT='models'; os.makedirs(OUT,exist_ok=True)
CANDS=sys.argv[1].split(',') if len(sys.argv)>1 else ['Xenova/mobileclip_s0','Xenova/clip-vit-base-patch16','Xenova/clip-vit-base-patch32']
log={}
repo=None
for c in CANDS:
    try:
        fs=list_repo_files(c); log[c]=fs
        if any(f.startswith('onnx/vision_model') for f in fs): repo=c; break
    except Exception as e: log[c]=str(e)
json.dump(log,open(f'{OUT}/_repos.json','w'),indent=1)
assert repo, 'aucun modèle trouvé'
fs=log[repo]
def get(f):
    p=hf_hub_download(repo,f); return p
pre=json.load(open(get('preprocessor_config.json')))
json.dump(pre,open(f'{OUT}/preprocessor_config.json','w'),indent=1)
variants=[v for v in ['vision_model_quantized.onnx','vision_model_fp16.onnx','vision_model.onnx','vision_model_int8.onnx','vision_model_uint8.onnx'] if 'onnx/'+v in fs]
texts=[v for v in ['text_model.onnx','text_model_quantized.onnx'] if 'onnx/'+v in fs]
print('repo',repo,'variants',variants,'texts',texts)

def P(img):
    sz=pre.get('size',224); crop=pre.get('crop_size',sz)
    S=sz.get('shortest_edge') or sz.get('height') if isinstance(sz,dict) else sz
    C=(crop.get('height') if isinstance(crop,dict) else crop) or S
    w,h=img.size; k=S/min(w,h); img=img.resize((max(C,round(w*k)),max(C,round(h*k))),Image.BICUBIC)
    w,h=img.size; l=(w-C)//2; t=(h-C)//2; img=img.crop((l,t,l+C,t+C))
    a=np.asarray(img,dtype=np.float32)/255.0
    if pre.get('do_normalize',True):
        a=(a-np.array(pre.get('image_mean',[0.48145466,0.4578275,0.40821073]),np.float32))/np.array(pre.get('image_std',[0.26862954,0.26130258,0.27577711]),np.float32)
    return a.transpose(2,0,1)[None]

D=json.load(open('pokedex.json'))
ids=[p['id'] for p in D if 'im' in p]
os.makedirs('/tmp/art',exist_ok=True)
imgs={}
for i in ids:
    f=f'/tmp/art/{i}.png'
    if not os.path.exists(f):
        urllib.request.urlretrieve(f'https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/other/official-artwork/{i}.png',f)
    im=Image.open(f).convert('RGBA'); bg=Image.new('RGBA',im.size,(255,255,255,255)); bg.alpha_composite(im)
    # marge pour que le Pokémon entier reste dans le recadrage carré
    W=max(im.size); c=Image.new('RGB',(int(W*1.1),int(W*1.1)),(255,255,255)); c.paste(bg.convert('RGB'),((c.width-im.width)//2,(c.height-im.height)//2))
    imgs[i]=c

def outname(sess,key):
    ns=[o.name for o in sess.get_outputs()]
    for n in ns:
        if key in n: return n
    return ns[0]
meta={'repo':repo,'ids':ids,'variants':{}}
for v in variants:
    path=get('onnx/'+v); sess=ort.InferenceSession(path)
    inp=sess.get_inputs()[0].name; on=outname(sess,'image_embeds')
    E=[]
    for i in ids:
        x=P(imgs[i])
        if 'fp16' in v: x=x.astype(np.float16)
        e=sess.run([on],{inp:x})[0][0].astype(np.float32); E.append(e/np.linalg.norm(e))
    E=np.stack(E); os.system(f'cp {path} {OUT}/{v}')
    np.save(f'{OUT}/img_{v}.npy',E.astype(np.float16))
    meta['variants'][v]={'input':inp,'output':on,'dim':int(E.shape[1]),'bytes':os.path.getsize(path)}
    print(v,E.shape)
# textes
from tokenizers import Tokenizer
tok=Tokenizer.from_file(get('tokenizer.json'))
names=[p['nom_en'] for p in D if 'im' in p]
for v in texts:
    sess=ort.InferenceSession(get('onnx/'+v)); ins=[i.name for i in sess.get_inputs()]; on=outname(sess,'text_embeds')
    T=[]
    for n in names:
        ids_=tok.encode(f'an illustration of the Pokémon {n}').ids[:77]
        feed={'input_ids':np.array([ids_],np.int64)}
        if 'attention_mask' in ins: feed['attention_mask']=np.ones_like(feed['input_ids'])
        e=sess.run([on],feed)[0][0].astype(np.float32); T.append(e/np.linalg.norm(e))
    np.save(f'{OUT}/txt_{v}.npy',np.stack(T).astype(np.float16)); meta['text_'+v]={'inputs':ins,'output':on}
    break
json.dump(meta,open(f'{OUT}/meta.json','w'),indent=1)
