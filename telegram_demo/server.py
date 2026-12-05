"""Single-tester webhook server. Never import vision or expose model/data files."""
import hashlib
import hmac
import json
import os
import threading
import time
from collections import OrderedDict
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import httpx
os.environ.setdefault('BARTER_NER_PATH',str(__import__('pathlib').Path(__file__).resolve().parent.parent/'ner'/'user_model'))
from telegram_demo.proposals import ProposalConversation as Conversation
from telegram_demo.groq_provider import transcribe, ProviderUnavailable
from telegram_demo import vision_gate

app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
conversation=Conversation()
lock=threading.Lock()
seen=OrderedDict()
last_message=0.0
counters={'owner_text_updates':0,'owner_voice_updates':0,'owner_callback_updates':0,'outsider_updates':0,'duplicate_updates':0,'delivered_replies':0,'last_owner_update_id':None,'last_telegram_message_id':None,'last_delivery_at':None}

TURN_BUDGET=float(os.getenv('TURN_BUDGET_SECONDS','10'))
from concurrent.futures import ThreadPoolExecutor as _Pool, TimeoutError as _TurnTimeout
_TURN_POOL=_Pool(max_workers=4)
_CANNED={'material':'الخامة إيه بالتحديد؟ زي حديد تسليح أو نحاس خردة.',
         'quantity':'الكمية قد إيه وبأي وحدة؟',
         'condition':'حالتها إيه؟',
         'location':'الخامة موجودة فين؟',
         'phone':'تحب تحط رقم تواصل في الإعلان؟ ابعته أو اختار من غير رقم.',
         'title':'اكتب العنوان اللي تفضله.',
         'description':'اكتب الوصف الجديد.',
         'asking':'اكتب السعر الإجمالي بالجنيه اللي تحب تعرضه، أو اختار اقتراح النموذج.'}

def _deadline_reply(key):
    """Deterministic wording when a turn runs past its budget: the seller always gets an answer."""
    counters['turn_deadline_hits']=counters.get('turn_deadline_hits',0)+1
    state=conversation.sessions.get(key)
    slot=getattr(state,'pending',None)
    return _CANNED.get(slot) or 'استلمت بياناتك. ابعت الرسالة تاني عشان أكمل الإعلان.'

def _turn(fn,*a,**kw):
    """Run one conversation step under a hard wall-clock budget, on one shared bounded pool."""
    fut=_TURN_POOL.submit(fn,*a,**kw)
    try:
        return fut.result(timeout=TURN_BUDGET)
    except _TurnTimeout:
        return _deadline_reply(a[0] if a else None)
TOKEN=os.getenv('TELEGRAM_BOT_TOKEN','')
SECRET=os.getenv('TELEGRAM_WEBHOOK_SECRET','') or (hashlib.sha256(('barter-webhook-v1:'+TOKEN).encode()).hexdigest() if TOKEN else '')
OWNER=os.getenv('TELEGRAM_OWNER_ID','')

@app.get('/')
@app.get('/health')
def health():
    return {'status':'test_simulation','production_ready':False,
            'private_tester_only':True,'configured':bool(TOKEN and SECRET and OWNER and os.getenv('GROQ_API_KEY')),
            'chatbot':'user_spacy_NER_Groq_draft_pricing_reference','generative_llm':bool(os.getenv('GROQ_API_KEY')),
            'voice_enabled':bool(os.getenv('GROQ_API_KEY')),'price_is_live_market':False,'ui_version':'vision-hint-v5',
            'vision_enabled':os.getenv('VISION_ENABLED','0')=='1','vision_model':'dinov2-small-int8 + m11 head','vision_gate':0.6}

@app.middleware('http')
async def body_limit(request,call_next):
    if request.method=='POST':
        size=request.headers.get('content-length')
        if size and (not size.isdigit() or int(size)>16000):
            return JSONResponse({'error':'body_too_large'},status_code=413)
        body=await request.body()
        if len(body)>16000:return JSONResponse({'error':'body_too_large'},status_code=413)
    return await call_next(request)

def authorized(request):
    supplied=request.headers.get('x-telegram-bot-api-secret-token','')
    return bool(SECRET and hmac.compare_digest(supplied,SECRET))

@app.get('/internal/status')
def internal_status(request:Request):
    if not authorized(request):return JSONResponse({'error':'forbidden'},status_code=403)
    from telegram_demo.proposals import DRAFT_STATS
    return {'counters':dict(counters),'draft_stats':{k:(dict(v) if isinstance(v,dict) else v) for k,v in DRAFT_STATS.items()},
            'peak_rss_mb':round(__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss/1024,1)}

CHECK_SESSIONS=OrderedDict()

@app.get('/internal/draft-probe')
def internal_draft_probe(request:Request):
    if not authorized(request):return JSONResponse({'error':'forbidden'},status_code=403)
    from telegram_demo.groq_provider import probe_models
    models=[m.strip() for m in (request.query_params.get('models') or
            'llama-3.1-8b-instant,openai/gpt-oss-120b,openai/gpt-oss-20b').split(',') if m.strip()]
    original=request.query_params.get('text') or 'مروحة نوفال لم تعمل، القاعدة حديد خردة، عايز أبيعها'
    facts={'material_canonical':'حديد','material_raw':'حديد خردة','quantity_raw':'200 كيلو',
           'quantity_value':200.0,'quantity_unit':'كيلو','condition_detected':'خردة','location':'الجيزة'}
    return {'results':probe_models(models,original,facts)}

@app.post('/internal/check')
def internal_check(payload:dict,request:Request):
    if not authorized(request):return JSONResponse({'error':'forbidden'},status_code=403)
    # Integration check: no Telegram send and no user conversation state. A named session
    # keeps one conversation across requests, so the harness can send one message per
    # request, which is one model call per turn, the same cost as a live Telegram turn.
    sid=payload.get('session')
    test=None
    if isinstance(sid,str) and sid:
        with lock:
            test=CHECK_SESSIONS.get(sid)
            if test is None:
                test=Conversation();CHECK_SESSIONS[sid]=test
                while len(CHECK_SESSIONS)>20:CHECK_SESSIONS.popitem(last=False)
            else:CHECK_SESSIONS.move_to_end(sid)
    else:
        test=Conversation()
    replies=[];cards=[]
    def _iturn(fn,*a):
        fut=_TURN_POOL.submit(fn,*a)
        try:
            return fut.result(timeout=TURN_BUDGET)
        except _TurnTimeout:
            counters['turn_deadline_hits']=counters.get('turn_deadline_hits',0)+1
            st=test.sessions.get('internal-test'); slot=getattr(st,'pending',None)
            return _CANNED.get(slot) or 'استلمت بياناتك. ابعت الرسالة تاني عشان أكمل الإعلان.'
    messages=payload.get('messages',[])
    if not isinstance(messages,list) or len(messages)>16:return JSONResponse({'error':'invalid_test'},status_code=400)
    with lock:
        if payload.get('voice_base64'):
            import base64
            audio=base64.b64decode(payload['voice_base64'],validate=True)
            if len(audio)>9000:return JSONResponse({'error':'test_audio_too_large'},status_code=400)
            replies.append(_iturn(test.voice_preview,'internal-test',transcribe(audio)))
        if payload.get('photo_base64'):
            import base64, tempfile, os as _os
            try:
                raw=base64.b64decode(payload['photo_base64'],validate=True)
            except Exception:
                return JSONResponse({'error':'invalid_photo'},status_code=400)
            if not raw or len(raw)>8_000_000:return JSONResponse({'error':'photo_too_large'},status_code=400)
            try:
                with tempfile.NamedTemporaryFile(suffix='.jpg',delete=False) as fh:
                    fh.write(raw); path=fh.name
                try:
                    res=vision_gate.hint_for(path)
                finally:
                    try:_os.unlink(path)
                    except OSError:pass
                replies.append(str(_iturn(test.photo,'internal-test',res)))
                cards.append({'photo':{'status':res.get('status'),'material':res.get('material'),'confidence':res.get('confidence'),'production_validated':False}})
            except Exception:
                replies.append(str(_iturn(test.photo,'internal-test',None)))
                cards.append({'photo':{'status':'error','error':'vision_unavailable'}})
    pace=min(20.0,max(0.0,float(payload.get('pace') or 0)))
    for idx,text in enumerate(messages):
        if idx and pace: time.sleep(pace)
        with lock:
            try:
                if isinstance(text,dict) and isinstance(text.get('action'),str):
                    state=test.sessions.get('internal-test')
                    value=_iturn(test.callback,'internal-test','ad:'+str(getattr(state,'revision','0'))+':'+text['action']) if state else _iturn(test.reply,'internal-test','')
                else:value=_iturn(test.reply,'internal-test',text)
            except Exception as exc:
                # Never answer a test call with a bare 500: say what broke so it can be fixed.
                import traceback;traceback.print_exc()
                return JSONResponse({'error':'exception:%s: %s'%(type(exc).__name__,str(exc)[:300]),'at_turn':len(replies)},status_code=200)
            replies.append(str(value))
            cards.append(value.telegram() if hasattr(value,'telegram') else {'text':str(value)})
    return {'simulation':True,'sent_to_telegram':False,'replies':replies,'cards':cards,
            'peak_rss_mb':round(__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss/1024,1)}

@app.post('/telegram/webhook')
def webhook(payload:dict,request:Request):
    global last_message
    if not authorized(request):return JSONResponse({'error':'forbidden'},status_code=403)
    callback=payload.get('callback_query') or {}
    msg=callback.get('message',{}) if callback else (payload.get('message') or {})
    chat=msg.get('chat') or {}
    sender=callback.get('from',{}) if callback else (msg.get('from') or {})
    if not OWNER or chat.get('type')!='private' or str(chat.get('id'))!=OWNER or str(sender.get('id'))!=OWNER:
        counters['outsider_updates']+=1
        return {'ok':True}
    update_id=payload.get('update_id')
    if not isinstance(update_id,int):return {'ok':True}
    with lock:
        if update_id in seen:
            counters['duplicate_updates']+=1
            return {'ok':True}
        if not TOKEN:return JSONResponse({'error':'not_configured'},status_code=503)
        if time.monotonic()-last_message<0.7:
            return JSONResponse({'error':'retry_later'},status_code=429)
        counters['owner_callback_updates' if callback else ('owner_voice_updates' if msg.get('voice') else 'owner_text_updates')]+=1
        counters['last_owner_update_id']=update_id
        state_key=int(OWNER)
        # Keep conversation transition atomic with delivery as far as a single process permits.
        import copy
        old=copy.deepcopy(conversation.sessions.get(state_key))
        try:
            voice=msg.get('voice')
            photos=msg.get('photo') or []
            if callback:
                # Stop the client spinner before a possible provider call.
                try:
                    with httpx.Client(timeout=5) as client:
                        client.post('https://api.telegram.org/bot'+TOKEN+'/answerCallbackQuery',json={'callback_query_id':callback.get('id','')})
                except httpx.HTTPError:pass
                response=_turn(conversation.callback,state_key,callback.get('data',''))
            elif photos:
                best=max(photos,key=lambda p:(p.get('width',0)*p.get('height',0),p.get('file_size',0)))
                if os.getenv('VISION_ENABLED','0')!='1':
                    response=_turn(conversation.photo,state_key,None)
                else:
                    try:
                        raw=download_photo(best.get('file_id',''))
                        import tempfile
                        with tempfile.NamedTemporaryFile(suffix='.jpg',delete=False) as fh:
                            fh.write(raw); path=fh.name
                        try:
                            res=vision_gate.hint_for(path)
                        finally:
                            try: os.unlink(path)
                            except OSError: pass
                        response=_turn(conversation.photo,state_key,res)
                    except Exception:
                        response=_turn(conversation.photo,state_key,None)
            elif voice:
                duration=voice.get('duration',999)
                size=voice.get('file_size',0)
                if not isinstance(duration,(float,int)) or duration>90 or size>5_000_000:
                    response='الفويس طويل للتجربة. ابعت لحد ٩٠ ثانية وحجم أقل من ٥ ميجا.'
                else:
                    audio=download_voice(voice.get('file_id',''))
                    response=_turn(conversation.voice_preview,state_key,transcribe(audio))
            else:
                response=_turn(conversation.reply,state_key,msg.get('text'))
        except ProviderUnavailable:
            response='خدمة الفويس أو الصياغة مش متاحة دلوقتي. جرّب بعد شوية.'
        except (ValueError,OverflowError):
            response='القيمة مش مناسبة. اكتب كمية موجبة مع وحدتها.'
        except Exception:
            response='في مشكلة مؤقتة. جرّب تاني بعد شوية أو /reset.'
        try:
            body=response.telegram() if hasattr(response,'telegram') else {'text':str(response)}
            body['text']=body['text'][:4000]
            body.update(chat_id=int(OWNER),link_preview_options={'is_disabled':True})
            method='sendMessage'
            if callback and isinstance(msg.get('message_id'),int):
                method='editMessageText';body['message_id']=msg['message_id']
                body.setdefault('reply_markup',{'inline_keyboard':[]})
            else:body['protect_content']=True
            with httpx.Client(timeout=15) as client:
                result=client.post('https://api.telegram.org/bot'+TOKEN+'/'+method,json=body)
            success=result.status_code==200 and result.json().get('ok') is True
            if callback and result.status_code==400 and 'message is not modified' in str(result.json().get('description','')).lower():success=True
        except Exception:
            success=False
        if not success:
            if old is None:conversation.sessions.pop(state_key,None)
            else:conversation.sessions[state_key]=old
            return JSONResponse({'error':'delivery_pending'},status_code=503)
        counters['delivered_replies']+=1
        counters['last_telegram_message_id']=(result.json().get('result') or {}).get('message_id')
        counters['last_delivery_at']=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()
        seen[update_id]=True
        while len(seen)>512:seen.popitem(last=False)
        last_message=time.monotonic()
    return {'ok':True}


def _download(file_id, max_bytes, kind):
    """Read a bounded Telegram-owned object. Never log token URLs."""
    import re
    if not isinstance(file_id,str) or not file_id or len(file_id)>512:raise ValueError('bad_'+kind)
    try:
        with httpx.Client(timeout=20) as client:
            r=client.get('https://api.telegram.org/bot'+TOKEN+'/getFile',params={'file_id':file_id})
            if r.status_code!=200:raise ProviderUnavailable('telegram_'+kind+'_unavailable')
            info=r.json().get('result',{})
            path=info.get('file_path','')
            if not re.fullmatch(r'[A-Za-z0-9_./-]+',path) or '..' in path or info.get('file_size',0)>max_bytes:
                raise ValueError('bad_'+kind+'_file')
            data=bytearray()
            with client.stream('GET','https://api.telegram.org/file/bot'+TOKEN+'/'+path) as stream:
                if stream.status_code!=200:raise ProviderUnavailable('telegram_'+kind+'_unavailable')
                for chunk in stream.iter_bytes():
                    data.extend(chunk)
                    if len(data)>max_bytes:raise ValueError(kind+'_too_large')
            return bytes(data)
    except httpx.HTTPError:
        raise ProviderUnavailable('telegram_'+kind+'_unavailable') from None


def download_photo(file_id):
    """Largest Telegram photo size, capped so a photo can never exhaust memory."""
    return _download(file_id, 8_000_000, 'photo')


def download_voice(file_id):
    return _download(file_id, 5_000_000, 'audio')

# Private test bot: photo hints on by default (set VISION_ENABLED=0 on the service to turn them off).
os.environ.setdefault('VISION_ENABLED', '1')
