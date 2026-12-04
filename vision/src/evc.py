import json,numpy as np,collections,hashlib,os,pickle
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix,accuracy_score,f1_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
meta=json.load(open('meta.json'));FD=np.load('fd.npy');FC=np.load('fc.npy')
# label-conflicting duplicates: find via raw files
import glob
R=glob.glob('/tmp/repo/*/vision/data')[0]
byh=collections.defaultdict(set)
for d in ('raw','raw2'):
    for c in os.listdir(f'{R}/{d}'):
        for f in os.listdir(f'{R}/{d}/{c}'):
            byh[hashlib.sha256(open(f'{R}/{d}/{c}/{f}','rb').read()).hexdigest()].add(c)
conf={h for h,s in byh.items() if len(s)>1}
keep=[i for i,m in enumerate(meta) if m['sha'] not in conf]
print('conflict hashes',len(conf),'kept',len(keep))
meta=[meta[i] for i in keep];FD=FD[keep];FC=FC[keep]
n=lambda x:x/np.linalg.norm(x,axis=1,keepdims=True)
X={'dino':n(FD),'clip':n(FC),'both':np.hstack([n(FD),n(FC)])}
def cm_(c):
    if c=='steel_rusted':return 'rusted_iron'
    if c.startswith('steel_'):return 'iron_steel'
    if c.startswith('copper_'):return 'copper'
    if c in('brick_red','brick_white'):return 'brick'
    if c in('gravel','sand'):return 'sand_gravel'
    return c.split('_')[0]
y=np.array([cm_(m['cls']) for m in meta]);yfine=np.array([m['cls'] for m in meta]);st=np.array([m['src_type'] for m in meta])
grp=np.array([m['source_page'] or m['sha'] for m in meta])
classes=sorted(set(y))
inv={'classes':{c:{'n':int((y==c).sum()),'by_source':dict(collections.Counter(st[y==c])),'groups':len(set(grp[y==c]))} for c in classes},'total':len(y),'by_source':dict(collections.Counter(st)),'conflicting_label_hashes_dropped':len(conf)}
def cv(Xf,C):
    oof=np.empty(len(y),dtype=object)
    for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=0).split(Xf,y,grp):
        clf=LogisticRegression(C=C,max_iter=3000,class_weight='balanced').fit(Xf[tr],y[tr]);oof[te]=clf.predict(Xf[te])
    return oof
res={}
for k in X:
    for C in (1,10,100):
        o=cv(X[k],C);res[(k,C)]=(accuracy_score(y,o),f1_score(y,o,average='macro'),o);print(k,C,round(res[(k,C)][0],3),round(res[(k,C)][1],3),flush=True)
best=max(res,key=lambda k:res[k][1]);print('best',best)
oof=res[best][2]
fam=lambda c:c
def sub(mask):return dict(n=int(mask.sum()),acc=round(float((oof[mask]==y[mask]).mean()),4) if mask.sum() else None)
m={'protocol':'5-fold StratifiedGroupKFold, groups=source page (no page in both train and test), byte-identical dups and label-conflicting dups removed; out-of-fold predictions','config':{'features':best[0],'C':best[1]},
 'overall_acc':round(res[best][0],4),'macro_f1':round(res[best][1],4),'family_acc':round(float(np.mean([fam(a)==fam(b) for a,b in zip(oof,y)])),4),
 'by_source':{s:sub(st==s) for s in sorted(set(st))},
 'grid':{f'{k[0]}_C{k[1]}':{'acc':round(v[0],4),'macro_f1':round(v[1],4)} for k,v in res.items()},'inventory':inv}
pc={}
for c in classes:
    mk=y==c;pc[c]={'n':int(mk.sum()),'recall':round(float((oof[mk]==c).mean()),3),'precision':round(float((y[oof==c]==c).mean()),3) if (oof==c).any() else None,'top_confusions':dict(collections.Counter(oof[mk&(oof!=c)]).most_common(3))}
m['per_class']=pc
# user's test
iron=[c for c in classes if c.startswith('steel_')];
def fr(cs,fn):
    mk=np.isin(y,cs);return dict(n=int(mk.sum()),acc=round(float(np.mean([fn(a) for a in oof[mk]])),3))
m['user_test']={c:dict(n=int((y==c).sum()),recall=round(float((oof[y==c]==c).mean()),3)) for c in ('iron_steel','copper','rusted_iron')}
for c in ('iron_steel','copper','rusted_iron'):
    for s_ in sorted(set(st)):
        mk=(y==c)&(st==s_)
        if mk.any(): m['user_test'][f'{c} | source={s_}']=dict(n=int(mk.sum()),recall=round(float((oof[mk]==c).mean()),3))
cm=confusion_matrix(y,oof,labels=classes)
fig,ax=plt.subplots(figsize=(9,8));ax.imshow(cm,cmap='Blues')
ax.set_xticks(range(len(classes)));ax.set_yticks(range(len(classes)));ax.set_xticklabels(classes,rotation=90);ax.set_yticklabels(classes)
for i in range(len(classes)):
    for j in range(len(classes)):
        if cm[i,j]:ax.text(j,i,cm[i,j],ha='center',va='center',fontsize=9,color='white' if cm[i,j]>cm.max()/2 else 'black')
ax.set_xlabel('predicted');ax.set_ylabel('true');ax.set_title(f'Out-of-fold confusion matrix (source-grouped 5-fold), acc={m["overall_acc"]}, n={len(y)}');plt.tight_layout();plt.savefig('confusion_matrix_coarse10.png',dpi=110)
json.dump(m,open('metrics_coarse10.json','w'),ensure_ascii=False,indent=1)
clf=LogisticRegression(C=best[1],max_iter=3000,class_weight='balanced').fit(X[best[0]],y)
pickle.dump({'head':clf,'classes':list(clf.classes_),'features':best[0]},open('head_coarse10.pkl','wb'))
print(json.dumps({k:m[k] for k in ('overall_acc','macro_f1','family_acc','by_source','user_test')},indent=1))
print(json.dumps(inv['by_source']));
for c in classes:print(c,pc[c])
