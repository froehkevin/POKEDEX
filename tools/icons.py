from PIL import Image, ImageDraw
def icon(S, maskable=False):
    k=4; W=S*k; im=Image.new('RGB',(W,W),'#d10a2c'); g=ImageDraw.Draw(im)
    g.polygon([(0,0),(W,0),(W,W*.30),(W*.62,W*.30),(W*.52,W*.40),(0,W*.40)],fill='#e3123a')
    g.rectangle([0,W*.40,W,W*.43],fill='#8f071c')
    sc=.78 if maskable else 1; cx,cy,r=W*.5,W*.6,W*.26*sc
    g.ellipse([cx-r-W*.035,cy-r-W*.035,cx+r+W*.035,cy+r+W*.035],fill='#7d0619')
    g.ellipse([cx-r,cy-r,cx+r,cy+r],fill='#f2f2f2'); r2=r*.8
    for i,c in enumerate(['#0b4f98','#1f8fe0','#6cc6ff']):
        rr=r2*(1-i*.28); ox=-(r2-rr)*.4; g.ellipse([cx+ox-rr,cy+ox-rr,cx+ox+rr,cy+ox+rr],fill=c)
    rr=r2*.16; g.ellipse([cx-r2*.45-rr,cy-r2*.45-rr,cx-r2*.45+rr,cy-r2*.45+rr],fill='#e9f7ff')
    y=W*.15*(1 if not maskable else 1.25); lr=W*.045
    for i,c in enumerate(['#ff2b3a','#ffd12e','#43c45f']):
        x=W*(.22 if not maskable else .28)+i*W*.12; g.ellipse([x-lr,y-lr,x+lr,y+lr],fill=c,outline='#7d0619',width=int(W*.008))
    return im.resize((S,S),Image.LANCZOS)
icon(180).save('site/icons/apple-touch-icon.png') if False else None
import os; os.makedirs('site/icons',exist_ok=True)
icon(180).save('site/icons/apple-touch-icon.png'); icon(192).save('site/icons/icon-192.png'); icon(512).save('site/icons/icon-512.png'); icon(512,True).save('site/icons/maskable-512.png')
