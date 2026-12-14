"""Télécharge le modèle MobileCLIP-S0 (ONNX, conversion Xenova) dans models/src/.
Les empreintes sont ensuite calculées par tools/models/embed.py."""
import os, shutil, sys
from huggingface_hub import hf_hub_download
repo=sys.argv[1].split(',')[0] if len(sys.argv)>1 else 'Xenova/mobileclip_s0'
OUT='models/src'; os.makedirs(OUT,exist_ok=True)
for f in ['preprocessor_config.json','tokenizer.json','config.json','onnx/vision_model.onnx','onnx/vision_model_fp16.onnx','onnx/vision_model_quantized.onnx','onnx/vision_model_uint8.onnx','onnx/text_model.onnx']:
    try: shutil.copy(hf_hub_download(repo,f),os.path.join(OUT,os.path.basename(f))); print('ok',f)
    except Exception as e: print('absent',f,e)

# Empreintes des noms (modèle texte trop lourd pour le dépôt : calcul ici puis suppression)
import json, numpy as np, onnxruntime as ort
from tokenizers import Tokenizer
D=json.load(open('pokedex.json'))
P=[p for p in D if 'im' in p]
tok=Tokenizer.from_file(f'{OUT}/tokenizer.json')
sess=ort.InferenceSession(f'{OUT}/text_model.onnx'); ins=[i.name for i in sess.get_inputs()]; outs=[o.name for o in sess.get_outputs()]
print('text inputs',ins,'outputs',outs)
on=next((o for o in outs if 'embed' in o),outs[0])
pad=tok.token_to_id('<|endoftext|>') or 0
res={}
for tmpl in ['a picture of {}, a Pokémon','{}']:
    T=[]
    for p in P:
        n=p['nom_en'] if p['forme_par_defaut'] or not p.get('nom_forme_en') else p['nom_en']
        ids=tok.encode(tmpl.format(n)).ids[:77]
        x=np.array([ids+[pad]*(77-len(ids))],np.int64)
        feed={ins[0]:x}
        if 'attention_mask' in ins: feed['attention_mask']=(np.arange(77)<len(ids)).astype(np.int64)[None]
        e=sess.run([on],feed)[0][0].astype(np.float32); T.append(e/np.linalg.norm(e))
    res[tmpl]=np.stack(T)
np.save(f'{OUT}/txt.npy',((res['a picture of {}, a Pokémon']+res['{}'])/2).astype(np.float32))
json.dump({'ids':[p['id'] for p in P],'inputs':ins,'outputs':outs},open(f'{OUT}/txt_meta.json','w'))
os.remove(f'{OUT}/text_model.onnx')
