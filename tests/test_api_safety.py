"""Local safety regression tests. Not independent model evaluation."""
import asyncio
import math
import pytest
from fastapi.testclient import TestClient
from integration import api
from integration.pipeline import analyze_ad, parse_quantity, verify_image, detect_condition, check_ask

client=TestClient(api.app)


def test_body_limit_before_json_parsing():
    response=client.post('/analyze',content=b'x'*65537,headers={'Content-Type':'application/json'})
    assert response.status_code==413


def test_chunked_body_limit_does_not_trust_content_length():
    async def exercise():
        called=False
        async def downstream(scope,receive,send):
            nonlocal called
            called=True
        incoming=iter([
            {'type':'http.request','body':b'x'*40000,'more_body':True},
            {'type':'http.request','body':b'x'*30000,'more_body':False},
        ])
        sent=[]
        async def receive(): return next(incoming)
        async def send(message): sent.append(message)
        middleware=api.BodyLimitMiddleware(downstream)
        await middleware({'type':'http','method':'POST','path':'/analyze','headers':[(b'content-length',b'10')]},receive,send)
        assert called is False
        assert sent[0]['status']==413
    asyncio.run(exercise())


def test_liveness_is_not_readiness():
    assert client.get('/health').json()['production_ready'] is False
    response=client.get('/ready')
    assert response.status_code==503
    assert response.json()['production_ready'] is False


@pytest.mark.parametrize('text',['','   ','\n\t','x'*10001,5,None])
def test_invalid_text_rejected(text):
    assert client.post('/analyze',json={'text':text}).status_code==422


@pytest.mark.parametrize('price',[-1,0,True,'500','NaN','Infinity'])
def test_invalid_price_rejected(price):
    assert client.post('/analyze',json={'text':'حديد','asking_total_price':price}).status_code==422


@pytest.mark.parametrize('token',['NaN','Infinity','-Infinity','1e999'])
def test_nonfinite_json_rejected_without_serialization_error(token):
    response=client.post('/analyze',content='{"text":"حديد","asking_total_price":'+token+'}',headers={'Content-Type':'application/json'})
    assert response.status_code==422
    assert 'input' not in response.json()['detail'][0]


def test_file_path_cannot_be_smuggled_into_public_request():
    assert client.post('/analyze',json={'text':'حديد','image_path':'/etc/passwd'}).status_code==422


@pytest.mark.parametrize('text',[
    'حديد مش جديد', 'مواسير غير مستعمل', 'صاج مفيش صدأ',
    'خشب بدون صدأ', 'حديد جديد ومستعمل', 'صاج صدأ ومستعمل',
    'حديد جديد من غير صدأ',
])
def test_negated_or_conflicting_conditions_are_unknown(text):
    assert detect_condition(text) is None


def test_longest_condition_phrase_survives_conservative_guard():
    assert detect_condition('خشب شبه جديد')=='مستعمل'


def test_unknown_condition_cannot_become_new_price_position():
    result=analyze_ad('عندي ٣٠ طن حديد تسليح في العاشر من رمضان',asking_total_price=1900000)
    assert result['entities']['condition_detected'] is None
    assert result['pricing']['position']=='cannot_say'
    assert result['pricing']['reason'].startswith('condition')
    assert result['pricing']['band'] is None
    assert result['production_ready'] is False


def test_bag_weight_is_not_assumed():
    result=check_ask('أسمنت','جديد',50,'شيكارة',150000)
    assert result['position']=='cannot_say'
    assert result['band'] is None


def test_missing_unit_is_not_assumed():
    assert check_ask('حديد تسليح','جديد',10,None,400000)['position']=='cannot_say'


def test_linear_metres_are_not_cubic_metres():
    assert check_ask('رمل','جديد',10,'متر',400000)['position']=='cannot_say'


def test_kg_is_not_silently_converted_to_tonnes():
    result=check_ask('حديد تسليح','جديد',1000,'كيلو',39000)
    assert result['position']=='cannot_say'


def test_generic_material_assumption_cannot_issue_position():
    result=check_ask('حديد تسليح','جديد',10,'طن',400000,material_confirmed=False)
    assert result['position']=='cannot_say'
    assert 'material' in result['reason']


def test_known_slice_returns_neutral_position_not_verdict():
    result=check_ask('حديد تسليح','جديد',30,'طن',1200000)
    assert result['position'] in ('below_published_band','within_published_band','above_published_band')
    assert 'verdict' not in result and 'is_fair' not in result
    assert result['band']['rows']>=2


def test_scrap_condition_does_not_borrow_new_band():
    result=check_ask('حديد تسليح','هالك',30,'طن',1200000)
    assert result['position']=='cannot_say'


@pytest.mark.parametrize('quantity',[0,-5,True,float('inf'),float('nan')])
def test_invalid_quantity_rejected(quantity):
    with pytest.raises(ValueError):
        check_ask('حديد تسليح','جديد',quantity,'طن',5000)


@pytest.mark.parametrize('text',['-٥ طن','5e10 طن','1,000 طن','1٬000 طن','9'*400+' طن'])
def test_ambiguous_or_nonfinite_quantity_not_silently_misread(text):
    assert parse_quantity(text)[0] is None


def test_vision_is_blocked_without_reading_file_or_loading_model():
    result=verify_image('/does/not/exist.jpg','حديد تسليح')
    assert result['status']=='blocked_integrity_review'
    assert result['match'] is None
    assert result['confidence'] is None
    assert result['visual_condition_supported'] is False


def test_local_capacity_limit_returns_429(monkeypatch):
    class Full:
        def acquire(self,blocking=False): return False
    monkeypatch.setattr(api,'_INFERENCE_SLOTS',Full())
    response=client.post('/analyze',json={'text':'حديد'})
    assert response.status_code==429
    assert response.headers['Retry-After']=='1'


def test_backend_value_error_becomes_422(monkeypatch):
    def bad(*args,**kwargs): raise ValueError('private value must not be echoed')
    monkeypatch.setattr(api,'analyze_ad',bad)
    response=client.post('/analyze',json={'text':'حديد'})
    assert response.status_code==422
    assert 'private value' not in response.text
