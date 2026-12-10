import os,glob,csv,hashlib,re,json,numpy as np,torch
from PIL import Image
from transformers import AutoModel, CLIPModel, AutoImageProcessor, CLIPProcessor
torch.set_num_threads(1)
R = str(__import__('pathlib').Path(__file__).resolve().parent.parent / 'data')  # was a hardcoded sandbox path
prov={}
for p in ('provenance.csv','provenance2.csv'):
    for r in csv.DictReader(open(f'{R}/{p}')): prov[(r['class'],r['file'])]=r
meta=[]
for d in ('raw','raw2'):
    for c in sorted(os.listdir(f'{R}/{d}')):
        for f in sorted(os.listdir(f'{R}/{d}/{c}')):
            path=f'{R}/{d}/{c}/{f}'
            h=hashlib.sha256(open(path,'rb').read()).hexdigest()
            r=prov.get((c,f))
            if not r:
                r=next((v for (cc,ff),v in prov.items() if ff==f),None)
            sp=r['source_page'] if r else ''
            dom=re.sub(r'https?://([^/]+)/?.*',r'\1',sp) if sp else 'unknown'
            if 'opensooq' in dom: st='opensooq_listing'
            elif 'wikimedia' in dom or 'flickr' in dom: st='commons_flickr'
            elif r: st='egy_company_page'
            else: st='unknown'
            meta.append(dict(path=path,cls=c,file=f,sha=h,source_page=sp,domain=dom,src_type=st,license=r['license'] if r else ''))
# dedupe by sha (keep first), record dup count
seen={};out=[];dups=0
for m in meta:
    if m['sha'] in seen: dups+=1;continue
    seen[m['sha']]=1;out.append(m)
print('files',len(meta),'unique bytes',len(out),'dups',dups)
meta=out
dev='cpu'
dino=AutoModel.from_pretrained('facebook/dinov2-small').eval(); dp=AutoImageProcessor.from_pretrained('facebook/dinov2-small')
clip=CLIPModel.from_pretrained('openai/clip-vit-base-patch32').eval(); cp=CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
FD,FC=[],[]
with torch.no_grad():
    for i in range(0,len(meta),16):
        ims=[Image.open(m['path']).convert('RGB') for m in meta[i:i+16]]
        o=dino(**dp(images=ims,return_tensors='pt'))
        FD.append(torch.cat([o.last_hidden_state[:,0],o.last_hidden_state[:,1:].mean(1)],1).numpy())
        g=clip.get_image_features(**cp(images=ims,return_tensors='pt'))
        FC.append((g.pooler_output if hasattr(g,'pooler_output') else g).numpy())
        print(i,flush=True)
np.save('fd.npy',np.concatenate(FD));np.save('fc.npy',np.concatenate(FC))
json.dump(meta,open('meta.json','w'))
