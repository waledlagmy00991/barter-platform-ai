import json,sys,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent.parent
sys.path.insert(0,str(ROOT/'chatbot'))
from barter_bot import entities as E, extractor_plus as EP
from barter_bot.textnorm import normalize
rows=[json.loads(l) for l in open(ROOT/'ner'/'data'/'test.jsonl',encoding='utf-8')]
cl=cq=tl=tq=0; miss=[]
for r in rows:
    t=r['text']
    for s,e,lab in r['entities']:
        gold=normalize(t[s:e])
        if lab=='LOCATION':
            tl+=1; p=EP.extract_city(t)
            ok = p is not None and (p in gold or gold in p)
            cl+=bool(ok)
            if not ok: miss.append(('L',gold,p))
        if lab=='QUANTITY':
            tq+=1; q=EP.extract_quantity(t)
            g2=re.sub(r'(\d)\s*ونص',r'\1.5',gold); m=re.match(r'(\d+(?:\.\d+)?)',g2)
            gv=float(m.group(1)) if m else EP._words_value(re.sub(r'\b(?:طن|كيلو|كجم|متر|مكعب|مربع|شيكاره|شكاير|لوح|طولي|جرام|بالته|طوبه|الف طوبه)\b','',g2).split())
            ok = q is not None and gv is not None and abs(q['value']-gv)<1e-9
            cq+=bool(ok)
            if not ok: miss.append(('Q',gold,q))
print('location',cl,tl,round(cl/tl,3),'quantity',cq,tq,round(cq/tq,3))
for m in miss[:25]: print(m)
