"""One FastAPI process that serves every model service in this repository.

    uvicorn app.main:app --port 8000

Models are mounted from app/registry.py. Each one is imported in isolation: if a
service cannot load (missing dependency, missing artifact) it is reported in
/health as unavailable and its endpoints answer 503, while the rest of the
process keeps serving. That is deliberate. A demo that dies because one optional
model is missing is worse than a demo that says which part is missing.
"""
import importlib.util
import os
import sys

from fastapi import FastAPI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.registry import MODELS  # noqa: E402
from app import adapters  # noqa: E402

app = FastAPI(title='barter-platform-ai', version='1.0.0')
STATUS = {}


def load_service(entry):
    """Import one service file and return its FastAPI app."""
    path = os.path.join(ROOT, entry['file'])
    spec = importlib.util.spec_from_file_location(entry['module'], path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load {entry["file"]}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[entry['module']] = module
    spec.loader.exec_module(module)
    return module.app


for _entry in MODELS:
    try:
        app.mount(_entry['prefix'], load_service(_entry))
        STATUS[_entry['name']] = {'mounted_at': _entry['prefix'], 'error': None}
    except Exception as exc:  # noqa: BLE001
        STATUS[_entry['name']] = {'mounted_at': None,
                                  'error': f'{type(exc).__name__}: {exc}'}

app.include_router(adapters.router)


@app.get('/health')
def health():
    return {
        'status': 'ok',
        'services': STATUS,
        'native': adapters.STATUS,
        'production_ready': False,
    }
