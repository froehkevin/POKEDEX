"""Télécharge le modèle MobileCLIP-S0 (ONNX, conversion Xenova) dans models/src/.
Les empreintes sont ensuite calculées par tools/models/embed.py."""
import os, shutil, sys
from huggingface_hub import hf_hub_download
repo=sys.argv[1].split(',')[0] if len(sys.argv)>1 else 'Xenova/mobileclip_s0'
OUT='models/src'; os.makedirs(OUT,exist_ok=True)
for f in ['preprocessor_config.json','tokenizer.json','config.json','onnx/vision_model.onnx','onnx/vision_model_fp16.onnx','onnx/vision_model_quantized.onnx','onnx/vision_model_uint8.onnx','onnx/text_model.onnx']:
    try: shutil.copy(hf_hub_download(repo,f),os.path.join(OUT,os.path.basename(f))); print('ok',f)
    except Exception as e: print('absent',f,e)
