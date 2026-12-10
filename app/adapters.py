"""Price check and bot turn, in this process.

Both are standard-library services in their own folders (pricing/src/pricing_api.py
and chatbot/barter_bot/service.py). Here they are exposed as two routes on the
same port as everything else, so the backend has one base URL to talk to. The
standalone servers still work and are what the containers run.
"""
import threading

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, StrictStr

ROOT_ERROR = {}
STATUS = {'price': 'not loaded', 'chat': 'not loaded'}
_engine = {}
_lock = threading.Lock()

router = APIRouter()


def _price_engine():
    if 'price' in _engine:
        return _engine['price']
    with _lock:
        if 'price' not in _engine:
            from pricing.src.price_engine import PriceEngine
            from pathlib import Path
            data = Path(__file__).resolve().parent.parent / 'pricing' / 'data' / 'prices.csv'
            _engine['price'] = PriceEngine.from_csv(data)
            STATUS['price'] = 'ready'
    return _engine['price']


def _bot():
    if 'chat' in _engine:
        return _engine['chat']
    with _lock:
        if 'chat' not in _engine:
            from chatbot.barter_bot.service import Engine
            _engine['chat'] = Engine()
            STATUS['chat'] = 'ready'
    return _engine['chat']


class PriceRequest(BaseModel):
    category: StrictStr = Field(min_length=1, max_length=200)
    unit: StrictStr = Field(min_length=1, max_length=50)
    price: float = Field(gt=0, allow_inf_nan=False, strict=True)
    item: str | None = None
    tier: str | None = None
    tax: str | None = None
    condition: str | None = 'new'


class ChatRequest(BaseModel):
    session_id: StrictStr = Field(min_length=1, max_length=128)
    text: str = ''
    button: str | None = None


@router.post('/price/check')
def price_check(request: PriceRequest):
    try:
        engine = _price_engine()
    except Exception as exc:  # noqa: BLE001
        STATUS['price'] = f'unavailable: {type(exc).__name__}: {exc}'
        raise HTTPException(status_code=503, detail=STATUS['price'])
    verdict = engine.check(category=request.category, unit=request.unit,
                           price=request.price, item=request.item, tier=request.tier,
                           tax=request.tax, condition=request.condition or 'new')
    body = {'status': verdict.status, 'position': verdict.position or 'cannot_say',
            'reason': verdict.reason, 'price': verdict.price}
    if verdict.estimate is not None:
        body['estimate'] = {k: getattr(verdict.estimate, k, None)
                            for k in ('low', 'mid', 'high', 'n_rows', 'basis')
                            if hasattr(verdict.estimate, k)}
    return body


@router.post('/chat/message')
def chat_message(request: ChatRequest):
    try:
        engine = _bot()
    except Exception as exc:  # noqa: BLE001
        STATUS['chat'] = f'unavailable: {type(exc).__name__}: {exc}'
        raise HTTPException(status_code=503, detail=STATUS['chat'])
    try:
        return engine.handle_message(request.session_id, request.text, request.button)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
