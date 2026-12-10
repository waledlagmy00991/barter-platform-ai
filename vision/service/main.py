"""Photo in, material hint out.

The cascade, in this exact order:

  1. family      what is this? metal, or another family (wood, cement, brick, ceramic,
                 glass, plastic, sand, gravel, paint). SigLIP zero-shot when it is
                 available (optional, off by default), otherwise our iron gate, which
                 can only say "iron" or "not iron".
  2. metal       our heads: the iron gate, then the copper/aluminium split.
  3. iron        the form head and the rust head.
  4. not iron    name the material and say nothing about form or rust.

Every level abstains rather than guesses. Nothing here verifies grade, quantity, price,
reuse or safety, and the photo is never stored.

Artifacts come from VISION_ARTIFACTS when it is set, otherwise from ../artifacts next to
this folder. /health lists which files it found, so a missing artifact is a message and
not a stack trace.
"""
import io
import os

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.environ.get('VISION_ARTIFACTS') or os.path.join(BASE, 'artifacts')

# The encoder and the iron gate exist under two names in this repository: the training
# run named them m11-*, the deploy bundle named them by role. Either is accepted.
FILES = {
    'encoder': ('dinov2_small_int8.onnx', '1-m11_dinov2_int8.onnx'),
    'gate': ('iron_gate.npz', '4-iron_gate.npz'),
    'type': ('iron_type.npz',),
    'rust': ('iron_rust.npz',),
    'metal_cu_al': ('metal_cu_al.npz',),
}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

NOTE = 'التخمين ده جاي من موديل اتدرّب على مجموعة صور صغيرة، فاعتبره تلميح مش تأكيد.'
NOTE_ZS = 'التخمين ده من موديل عام (zero-shot) مش من صور اتدرّبنا عليها، فاعتبره تلميح مش تأكيد.'
TYPE_AR = {'rebar': 'سيخ حديد تسليح', 'pipe': 'ماسورة حديد', 'sheet': 'ألواح صاج',
           'beam': 'كمرة أو زاوية', 'wire': 'سلك حديد', 'scrap': 'خردة حديد مخلوطة',
           'object': 'قطعة حديد مش من أشكال البناء المعروفة'}
RUST_AR = {'none': 'مفيش صدأ باين', 'light': 'صدأ خفيف', 'medium': 'صدأ متوسط', 'heavy': 'صدأ كتير'}
FAMILY_AR = {'iron': 'حديد', 'copper': 'نحاس', 'aluminium': 'ألومنيوم', 'wood': 'خشب',
             'cement': 'أسمنت أو خرسانة', 'sand': 'رمل', 'gravel': 'زلط', 'brick': 'طوب',
             'ceramic': 'سيراميك', 'plastic': 'بلاستيك', 'glass': 'إزاز', 'paint': 'دهانات'}
FAMILIES = ['iron', 'copper', 'aluminium', 'wood', 'cement', 'sand', 'gravel', 'brick',
            'ceramic', 'plastic', 'glass', 'paint']
FAMILY_PROMPTS = {
    'iron': ['a photo of iron', 'a photo of steel', 'a photo of rusty iron metal',
             'a photo of an iron bar or pipe'],
    'copper': ['a photo of copper', 'a photo of copper metal', 'a photo of copper wire or pipe',
               'a photo of a reddish copper object'],
    'aluminium': ['a photo of aluminium', 'a photo of aluminum', 'a photo of aluminium metal',
                  'a photo of a silver aluminium profile'],
    'wood': ['a photo of wood', 'a photo of timber planks', 'a photo of wooden boards'],
    'cement': ['a photo of cement', 'a pile of cement powder', 'a photo of cement bags'],
    'sand': ['a photo of sand', 'a pile of construction sand', 'a photo of yellow sand'],
    'gravel': ['a photo of gravel', 'a pile of crushed stone', 'a photo of aggregate stones'],
    'brick': ['a photo of bricks', 'a stack of red bricks', 'a photo of brick blocks'],
    'ceramic': ['a photo of ceramic tiles', 'a photo of ceramic material', 'a stack of ceramic tiles'],
    'plastic': ['a photo of plastic', 'a pile of plastic waste', 'a photo of plastic pipes'],
    'glass': ['a photo of glass', 'a sheet of glass', 'a photo of broken glass pieces'],
    'paint': ['a bucket of paint', 'a photo of paint cans', 'a photo of paint'],
}
SIGLIP_ID = os.environ.get('VISION_SIGLIP_MODEL', 'google/siglip-base-patch16-224')
SIGLIP_GATE = 0.20   # measured: 0.939 of our metal photos land on a metal family, 0.113 of non-metal photos do

app = FastAPI(title='barter-vision', version='2.0.0')
_state = {'session': None, 'heads': {}, 'error': None, 'files': {},
          'siglip': None, 'siglip_error': None}


def _find(kind):
    """First existing file for a role, and the path that was used."""
    for name in FILES[kind]:
        path = os.path.join(ART, name)
        if os.path.exists(path):
            return path
    return None


def _load():
    if _state['session'] is not None or _state['error']:
        return
    missing = []
    paths = {}
    for kind in FILES:
        path = _find(kind)
        paths[kind] = os.path.basename(path) if path else None
        if path is None:
            missing.append(FILES[kind][0])
    _state['files'] = paths
    if missing:
        _state['error'] = ('missing_artifacts: ' + ', '.join(missing)
                           + f' in {ART}')
        return
    try:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        _state['session'] = ort.InferenceSession(
            _find('encoder'), so, providers=['CPUExecutionProvider'])
        for name in ('gate', 'type', 'rust', 'metal_cu_al'):
            z = np.load(_find(name), allow_pickle=True)
            _state['heads'][name] = {'coef': z['coef'], 'intercept': z['intercept'],
                                     'classes': [str(c) for c in z['classes']],
                                     'gate': float(z['gate'])}
    except Exception as exc:  # noqa: BLE001
        _state['error'] = f'{type(exc).__name__}: {exc}'


def _vec(out):
    for attr in ('image_embeds', 'text_embeds', 'pooler_output'):
        v = getattr(out, attr, None)
        if v is not None:
            return v
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def _load_siglip():
    """Optional family step. Off unless VISION_SIGLIP=1; falls back to the iron gate."""
    if _state['siglip'] is not None or _state['siglip_error']:
        return
    if os.environ.get('VISION_SIGLIP') != '1':
        _state['siglip_error'] = 'disabled'
        return
    try:
        import torch
        from transformers import AutoModel, AutoProcessor
        torch.set_num_threads(1)
        proc = AutoProcessor.from_pretrained(SIGLIP_ID)
        model = AutoModel.from_pretrained(SIGLIP_ID).eval()
        texts = []
        for fam in FAMILIES:
            inp = proc(text=FAMILY_PROMPTS[fam], padding='max_length', truncation=True,
                       return_tensors='pt')
            with torch.no_grad():
                t = _vec(model.get_text_features(**inp))
            texts.append(torch.nn.functional.normalize(t, dim=-1).mean(0))
        T = torch.nn.functional.normalize(torch.stack(texts), dim=-1).numpy()
        _state['siglip'] = {'proc': proc, 'model': model, 'text': T, 'torch': torch,
                            'scale': float(model.logit_scale.exp()),
                            'bias': float(model.logit_bias)}
    except Exception as exc:  # noqa: BLE001
        _state['siglip_error'] = f'{type(exc).__name__}: {exc}'


def _embed(data, size=224):
    im = Image.open(io.BytesIO(data)).convert('RGB')
    w, h = im.size
    if not w or not h:
        raise ValueError('empty_image')
    s = size / min(w, h)
    im = im.resize((max(size, int(round(w * s))), max(size, int(round(h * s)))), Image.BICUBIC)
    w, h = im.size
    l, t = (w - size) // 2, (h - size) // 2
    a = np.asarray(im.crop((l, t, l + size, t + size)), np.float32) / 255.0
    x = ((a - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    o = _state['session'].run(None, {'pixel_values': x})[0]
    f = np.concatenate([o[:, 0], o[:, 1:].mean(1)], 1)
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def _siglip_probs(data):
    sg = _state['siglip']
    im = Image.open(io.BytesIO(data)).convert('RGB')
    inp = sg['proc'](images=[im], return_tensors='pt')
    with sg['torch'].no_grad():
        v = _vec(sg['model'].get_image_features(**inp))
    v = sg['torch'].nn.functional.normalize(v, dim=-1).numpy()
    z = sg['scale'] * (v @ sg['text'].T) + sg['bias']
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(1, keepdims=True))[0]


def _proba(head, vec):
    z = vec @ head['coef'].T + head['intercept']
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(1, keepdims=True))[0]


def _out(family, source, conf, branch, **kw):
    o = {'family': family, 'family_source': source, 'family_confidence': round(float(conf), 3),
         'branch': branch, 'material': None, 'form': None, 'rust': None, 'abstained': False,
         'production_validated': False}
    o.update(kw)
    return o


@app.on_event('startup')
def _startup():
    _load()
    _load_siglip()


@app.get('/health')
def health():
    _load()
    _load_siglip()
    ok = _state['session'] is not None
    return {'status': 'ok' if ok else 'error',
            'error': _state['error'],
            'artifacts_dir': ART,
            'artifacts': _state['files'],
            'family_step': 'siglip' if _state['siglip'] else 'iron_gate',
            'siglip': {'enabled': os.environ.get('VISION_SIGLIP') == '1',
                       'available': _state['siglip'] is not None,
                       'note': _state['siglip_error']},
            'gates': {k: v['gate'] for k, v in _state['heads'].items()},
            'production_validated': False}


@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    _load()
    _load_siglip()
    if _state['session'] is None:
        raise HTTPException(status_code=503, detail=f'vision_unavailable: {_state["error"]}')
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail='empty_file')
    try:
        vec = _embed(data)
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=400, detail='unreadable_image')

    # ---- step 1: family -------------------------------------------------
    if _state['siglip']:
        p = _siglip_probs(data)
        i = int(p.argmax())
        family, conf, source = FAMILIES[i], float(p[i]), 'siglip'
        if conf < SIGLIP_GATE:
            family = None
    else:
        gp = _proba(_state['heads']['gate'], vec)
        p_iron = float(gp[_state['heads']['gate']['classes'].index('iron')])
        source = 'iron_gate'
        if p_iron >= _state['heads']['gate']['gate']:
            family, conf = 'iron', p_iron
        else:
            # Without the zero-shot family step we can say "not iron" and nothing more:
            # a binary copper/aluminium head has to answer one of the two for a wooden
            # board, which is exactly the plausible-but-wrong answer to avoid.
            family, conf = None, 1.0 - p_iron

    if family is None:
        msg = ('الصورة دي مش واضح إنها حديد، ومش هأكد خامة من صورة زي دي، '
               'محتاج صورة أقرب أو تجربة مغناطيس. ' + NOTE) if source == 'iron_gate' \
            else ('مش قادر أحدد الخامة من الصورة دي، محتاج صورة أقرب. ' + NOTE_ZS)
        return _out(None, source, conf, 'abstained', abstained=True, message_ar=msg)

    # ---- step 3: iron ---------------------------------------------------
    if family == 'iron':
        tp = _proba(_state['heads']['type'], vec)
        rp = _proba(_state['heads']['rust'], vec)
        th, rh = _state['heads']['type'], _state['heads']['rust']
        ti, ri = int(tp.argmax()), int(rp.argmax())
        out = _out('iron', source, conf, 'iron', material='iron',
                   form_confidence=round(float(tp[ti]), 3),
                   rust_confidence=round(float(rp[ri]), 3),
                   form_top3=[{'form': th['classes'][i], 'p': round(float(tp[i]), 3)}
                              for i in np.argsort(-tp)[:3]],
                   rust_top3=[{'rust': rh['classes'][i], 'p': round(float(rp[i]), 3)}
                              for i in np.argsort(-rp)[:3]])
        parts = ['الصورة شكلها حديد.']
        if tp[ti] >= th['gate']:
            out['form'] = th['classes'][ti]
            parts.append(f'أقرب شكل: {TYPE_AR.get(out["form"], out["form"])}.')
        else:
            parts.append('مش قادر أحدد شكل الحديد من الصورة دي، محتاج صورة أقرب.')
        level = rh['classes'][ri]
        if rp[ri] >= rh['gate'] and level in ('none', 'heavy'):
            out['rust'] = level
            parts.append(f'حالة السطح: {RUST_AR[level]}.')
        elif rp[ri] >= rh['gate']:
            parts.append('باين على السطح صدأ، بس مش هأقدر أحدد مستواه من الصورة دي.')
        else:
            parts.append('مستوى الصدأ مش واضح من الصورة دي.')
        if out['form'] is None and out['rust'] is None:
            out['abstained'] = True
        parts.append(NOTE)
        out['message_ar'] = ' '.join(parts)
        return out

    # ---- step 4: not iron ----------------------------------------------
    if family in ('copper', 'aluminium', 'metal_other'):
        cp = _proba(_state['heads']['metal_cu_al'], vec)
        ci = int(cp.argmax())
        head = _state['heads']['metal_cu_al']
        named = head['classes'][ci] if cp[ci] >= head['gate'] else None
        out = _out(None if family == 'metal_other' else family, source, conf, 'metal_other',
                   material=named, metal_confidence=round(float(cp[ci]), 3),
                   metal_top2=[{'metal': head['classes'][i], 'p': round(float(cp[i]), 3)}
                               for i in np.argsort(-cp)[:2]])
        if named:
            out['message_ar'] = f'الصورة شكلها {FAMILY_AR[named]}، ومش حديد. ' + NOTE
        else:
            out['abstained'] = True
            guess = FAMILY_AR.get(family)
            out['message_ar'] = ('الصورة دي معدن مش حديد، بس مش هأكد إذا كانت نحاس ولا ألومنيوم '
                                 'من الصورة دي، محتاج صورة أقرب أو تجربة مغناطيس. ' + NOTE) if not guess else \
                (f'الصورة أقرب لـ {guess}، بس مش هأكد من صورة زي دي، محتاج صورة أقرب أو تجربة مغناطيس. ' + NOTE)
        return out

    if family in FAMILY_AR:
        return _out(family, source, conf, 'non_metal', material=family,
                    message_ar=f'الصورة أقرب لـ {FAMILY_AR[family]}، ومش حديد. ' + NOTE_ZS)

    return _out(None, source, conf, 'abstained', abstained=True,
                message_ar='مش قادر أحدد الخامة من الصورة دي، محتاج صورة أقرب. ' + NOTE)
