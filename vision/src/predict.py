# usage: python predict.py head_coarse10.pkl img.jpg  (frozen DINOv2-small + CLIP ViT-B/32 embeddings -> logistic head)
import sys,pickle,numpy as np,torch
from PIL import Image
from transformers import AutoModel,CLIPModel,AutoImageProcessor,CLIPProcessor
h=pickle.load(open(sys.argv[1],'rb'));im=Image.open(sys.argv[2]).convert('RGB')
d=AutoModel.from_pretrained('facebook/dinov2-small').eval();c=CLIPModel.from_pretrained('openai/clip-vit-base-patch32').eval()
with torch.no_grad():
    o=d(**AutoImageProcessor.from_pretrained('facebook/dinov2-small')(images=im,return_tensors='pt')).last_hidden_state
    fd=torch.cat([o[:,0],o[:,1:].mean(1)],1).numpy()
    g=c.get_image_features(**CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')(images=im,return_tensors='pt'));fc=(g.pooler_output if hasattr(g,'pooler_output') else g).numpy()
n=lambda x:x/np.linalg.norm(x,axis=1,keepdims=True)
p=h['head'].predict_proba(np.hstack([n(fd),n(fc)]))[0]
for i in p.argsort()[::-1][:3]:print(h['classes'][i],round(float(p[i]),3))
