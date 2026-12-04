"""Photo material classifier for the private test bot.

Runs a frozen DINOv2-small encoder exported to ONNX (int8 MatMul weights) plus a
logistic head trained offline (m11). It only names a class when the head is
confident; otherwise it abstains. Nothing here verifies condition, grade,
quantity or price, and the photo never leaves the service.
"""
import glob
import json
import os
import threading

import numpy as np
from PIL import Image

ART = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'vision', 'artifacts')
GATE = 0.60
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
_lock = threading.Lock()
_state = {'session': None, 'meta': None, 'head': None, 'error': None}

# Vision class -> (Arabic label shown to the seller, canonical material, generic?)
LABELS = {
    'aluminum': ('ألومنيوم', 'ألومنيوم', False),
    'brass': ('نحاس أصفر', 'نحاس', False),
    'copper': ('نحاس أحمر', 'نحاس', False),
    'bricks': ('طوب', 'طوب أحمر', False),
    'plain_structural_steel': ('حديد قطاعات (كمر وزوايا)', 'حديد قطاعات', False),
    'plastics_pvc': ('بلاستيك / PVC', 'بلاستيك مجروش', False),
    'rebar_steel': ('حديد تسليح', 'حديد تسليح', False),
    'rusty_iron_scrap': ('حديد خردة صدئ', 'حديد خردة', False),
    'wood_mdf_plywood': ('خشب أو MDF', None, True),
}


def _find(pattern):
    hits = sorted(glob.glob(os.path.join(ART, pattern)))
    return hits[-1] if hits else None


def _load():
    if _state['session'] is not None or _state['error']:
        return _state['session']
    with _lock:
        if _state['session'] is not None or _state['error']:
            return _state['session']
        try:
            import onnxruntime as ort
            model = _find('*dinov2*int8*.onnx')
            head = _find('*m11_head*.npz')
            if not (model and head):
                raise RuntimeError('vision_artifacts_missing')
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            _state['session'] = ort.InferenceSession(model, so, providers=['CPUExecutionProvider'])
            _state['meta'] = {'gate': GATE, 'mean': MEAN, 'std': STD}
            _state['head'] = np.load(head, allow_pickle=True)
        except Exception as exc:  # noqa: BLE001 - degrade to text-only, never crash the bot
            _state['error'] = '%s: %s' % (type(exc).__name__, exc)
    return _state['session']


def available():
    _load()
    return _state['session'] is not None


def _tensor(path, size=224):
    im = Image.open(path).convert('RGB')
    w, h = im.size
    if not w or not h:
        raise ValueError('empty_image')
    s = size / min(w, h)
    im = im.resize((max(size, int(round(w * s))), max(size, int(round(h * s)))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - size) // 2, (h - size) // 2
    im = im.crop((left, top, left + size, top + size))
    a = np.asarray(im, dtype=np.float32) / 255.0
    meta = _state['meta']
    a = (a - np.array(meta['mean'], dtype=np.float32)) / np.array(meta['std'], dtype=np.float32)
    return a.transpose(2, 0, 1)[None].astype(np.float32)


def classify(path):
    """Return (class, probability) when confident, else (None, best_probability)."""
    if not _load():
        raise RuntimeError('vision_unavailable')
    out = _state['session'].run(None, {'pixel_values': _tensor(path)})[0]
    feat = np.concatenate([out[:, 0], out[:, 1:].mean(1)], 1)
    feat = feat / np.linalg.norm(feat, axis=1, keepdims=True)
    head = _state['head']
    logits = feat @ head['coef'].T + head['intercept']
    logits = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p = (p / p.sum(axis=1, keepdims=True))[0]
    best = int(p.argmax())
    label = str(head['classes'][best])
    prob = float(p[best])
    gate = float(_state['meta'].get('gate', 0.6))
    if prob < gate or label not in LABELS:
        return None, prob
    return label, prob


def describe(label, prob):
    ar, canonical, generic = LABELS[label]
    return ar, canonical, generic
