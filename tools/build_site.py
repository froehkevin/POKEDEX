import json, os
from PIL import Image
SRC='/mnt/project-files/base-de-donnees/'; OUT='/home/user/site/'
os.makedirs(OUT+'img',exist_ok=True)
d=json.load(open(SRC+'pokedex.json'))
have=[p for p in d if os.path.exists(f'/home/user/dl/{p["id"]}.png')]
N=10; per=N*N; idx={}
for C,pre,q in((240,'s',78),(96,'t',75)):
    for s in range(0,len(have),per):
        chunk=have[s:s+per]; sheet=Image.new('RGBA',(C*N,C*((len(chunk)+N-1)//N)),(0,0,0,0))
        for i,p in enumerate(chunk):
            im=Image.open(f'/home/user/dl/{p["id"]}.png').convert('RGBA'); im.thumbnail((C,C),Image.LANCZOS)
            sheet.paste(im,((i%N)*C+(C-im.width)//2,(i//N)*C+(C-im.height)//2))
            idx[p['id']]=[s//per,i]
        sheet.save(f'{OUT}img/{pre}{s//per}.webp','WEBP',quality=q,method=4)
for p in d:
    p.pop('image',None); p.pop('sprite',None)
    if p['id'] in idx: p['im']=idx[p['id']]
json.dump(d,open(OUT+'pokedex.json','w'),ensure_ascii=False,separators=(',',':'))
json.dump(json.load(open(SRC+'evolutions.json')),open(OUT+'evolutions.json','w'),ensure_ascii=False,separators=(',',':'))
print(len(idx))
