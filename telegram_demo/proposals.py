"""Concise, stateful private ad review. Never publishes or supplies seller contacts."""
import html
import re
import time
import uuid
from dataclasses import dataclass, field
from integration.pipeline import analyze_ad, AR_DIGITS, parse_quantity, map_material, detect_condition
from telegram_demo.price_ref import estimate_reference, grade_from_text, format_as_of
from telegram_demo.groq_provider import draft_proposal, converse, ProviderUnavailable

import copy as _copy
import functools as _functools

@_functools.lru_cache(maxsize=96)
def _analyze_cached(text):
    return analyze_ad(text)

def analyze_ad_cached(text):
    """Same extraction, cached by text: a replayed turn must not re-run the NER model."""
    return _copy.deepcopy(_analyze_cached(text))

import concurrent.futures as _cf

_DRAFT_POOL=_cf.ThreadPoolExecutor(max_workers=2)

def _draft_with_deadline(original,facts,deadline=8.0):
    """A draft that hangs must not hang the seller: run it in a worker and give up on time."""
    future=_DRAFT_POOL.submit(draft_proposal,original,facts)
    try:
        return future.result(timeout=deadline)
    except _cf.TimeoutError:
        future.cancel()
        raise ProviderUnavailable('draft_deadline_%ds'%int(deadline)) from None

DRAFT_STATS={'model_ok':0,'facts_ok':0,'fallback_provider':0,'fallback_consistency':0,'reasons':{}}


def _draft_reason(bucket, reason):
    DRAFT_STATS[bucket]=DRAFT_STATS.get(bucket,0)+1
    DRAFT_STATS['reasons'][reason]=DRAFT_STATS['reasons'].get(reason,0)+1


WELCOME=('أهلاً 👋 ابعت الخامة اللي عندك كتابة أو فويس، وأنا أظبط لك الإعلان.\n\n'
         'دي تجربة خاصة للمراجعة، بدون نشر. السعر تقديري مش تسعير سوق مباشر. '
         'النص والفويس بيتعالجوا عبر Groq بدون حفظ محتوى الاستدلال. /about للتفاصيل.')
ABOUT=('بنجمع تفاصيل عرض واحد، وبعدها نقترح عنوان ووصف وسعر تقديري لو البيانات تدعمه. '
       'السعر من نموذج تطويري على أسعار مصرية منشورة، مش معاملات بيع مؤكدة أو سوق مباشر. '
       'الدرجة الافتراضية بتظهر مع السعر. المكان والمقاسات مش عوامل في نموذج السعر. '
       'الفويس لحد ٩٠ ثانية، وبتأكد نصه الأول. مفيش فحص صور أو نشر أو بيع. '
       'المحادثة مؤقتة وبتتمسح عند إعادة تشغيل الخدمة. /reset لإعلان جديد.')
PHONE=re.compile(r'(?<!\d)(?:\+?20[\s-]?)?0?1[0125](?:[\s-]?\d){8}(?!\d)')
SKIP={'بدون رقم','من غير رقم','بلاش رقم','تخطي','تخطى','مش عايز رقم','لا','skip'}
CONFIRM={'تأكيد','تاكيد','صح','نعم','تمام','موافق'}
SLOT_LABELS={'material':'الخامة','quantity':'الكمية','condition':'الحالة','location':'المكان','phone':'التواصل',
             'title':'العنوان','description':'الوصف','asking':'السعر'}

_FALLBACK_TITLES=(
    '{qty} {material} {condition} في {place}',
    '{material} {condition} — {place}',
    '{qty} {material} للبيع في {place}',
    '{material} {condition} ب{qty}',
    '{qty} {material} في {place}',
    '{material} للبيع — {place}',
    '{material} {condition}',
    '{qty} {material}',
)
_FALLBACK_BODIES=(
    '{material} {condition} متاح للبيع، الكمية {qty}، ومكانها {place}.',
    'معايا {qty} {material} {condition} في {place}.',
    '{material} {condition}، الكمية {qty}، موجود في {place}.',
    'عندي {qty} {material} في {place}.',
    '{material} بكمية {qty}، موجود في {place}.',
    'الكمية {qty} {material}، والمكان {place}.',
    '{qty} {material} {condition} للبيع في {place}.',
    '{material} {condition} بكمية {qty}.',
    '{qty} {material} متاح للبيع في {place}.',
    '{material} {condition} للبيع، الكمية {qty}.',
    'عندي {material} {condition} بكمية {qty}.',
    '{qty} {material} {condition}.',
    '{material} متاح للبيع بكمية {qty}.',
    '{material} {condition}، موجود في {place}.',
    '{material} للبيع في {place}.',
    '{material} متاح للبيع.',
    'معروض للبيع {material}.',
    'متاح {material} للبيع.',
    '{material} معايا للبيع.',
    '{qty} {material} للبيع.',
    '{material}، الكمية {qty}.',
    '{material} للبيع بكمية {qty}.',
)
_FALLBACK_TURN={'n':0}

def _fill_shape(shapes,parts,start):
    """Rotate through the shapes whose slots all have a value, so two cards in a row
    never come out in the same shape."""
    ok=[]
    for tpl in shapes:
        keys=re.findall(r'\{(\w+)\}',tpl)
        if all(parts.get(x) for x in keys):ok.append(tpl)
    if not ok:return ''
    out=ok[start%len(ok)].format(**parts)
    return re.sub(r'\s+',' ',out).replace(' ،','،').strip()

def escape(value):return html.escape(str(value),quote=False)

def phone_from(text):
    found=PHONE.findall(text.translate(AR_DIGITS))
    return re.sub(r'[\s-]','',found[0]) if len(found)==1 else None

BAD_ADDRESS=('مستخدم','المستخدم')

SEG_SPLIT=re.compile(r'\s*[،,؛;]\s*|\.\s+')
FIELDY=('الكمية','كمية','كيلو','كجم','طن','لتر','متر','شيكارة','حبة','حالتها','حالته','الحالة','حالة',
        'موجودة','موجود','خامة','الخامة')

def value_only(text,slot):
    """Pull the value for one slot out of a full-sentence answer. A talkative seller often
    gives quantity, condition and place in one line; only the asked field belongs in that field."""
    segs=[s.strip() for s in SEG_SPLIT.split(text or '') if s.strip()]
    if not segs:return (text or '').strip()
    def fieldy(s):return any(w in s for w in FIELDY)
    if slot=='location':
        for s in reversed(segs):
            if re.search(r'(?:موجودة?|موجود)\s*(?:في|فى)',s) or not fieldy(s):
                return re.sub(r'^(?:موجودة?|موجود|الخامة)\s*(?:في|فى)?\s*','',s).strip()
        return segs[0]
    for s in segs:
        if not fieldy(s):return s
    return segs[0]



EG_PLACES=set("""القاهرة الجيزة الإسكندرية اسكندرية الدقهلية البحر الأحمر البحيرة الفيوم الغربية الإسماعيلية الاسماعيلية
المنوفية المنيا القليوبية الوادي الجديد السويس أسوان اسوان أسيوط بني سويف بورسعيد دمياط الشرقية جنوب سيناء
كفر الشيخ مطروح الأقصر الاقصر قنا شمال سيناء سوهاج حلوان طنطا المحلة المنصورة الزقازيق بنها دمنهور كفر الدوار
شبين الكوم الغردقة شرم الشيخ دهب نويبع سفاجا القصير رأس غارب أبو سمبل مرسى مطروح برج العرب العلمين السادات
بلبيس ميت غمر طلخا نبروه دكرنس أجا منية النصر شبرا الخيمة قليوب الخانكة القناطر بني مزار مغاغة ملوي سمالوط
أخميم جرجا طهطا المراغة البلينا أرمنت إسنا قفط دشنا نجع حمادي قوص الأقصر الفشن ببا إهناسيا الواسطى ناصر بني سويف
كفر الزيات بسيون سمنود زفتى السنطة قطور قلين كفر سعد شبراخيت إيتاي البارود أبو حماد فاقوس بلبيس ديرب
أبو كبير ههيا منشأة أبو عمر الزقازيق الإبراهيمية تمي الأمديد أولاد صقر قرية إدفو كوم أمبو دراو
مدينة نصر المعادي مصر الجديدة حلوان الهرم الدقي المهندسين الزمالك عابدين السيدة زينب المقطم التجمع الرحاب
مدينتي الشيخ زايد اكتوبر أكتوبر فيصل الوراق إمبابة بولاق روض الفرج عين شمس المطرية الزيتون النزهة
مصر القديمة دار السلام البساتين التبين طرة المعصرة الخليفة منشية ناصر شبرا المرج الخصوص الزاوية
مدينة 6 السلام النهضة الشروق العبور بدر حدائق أكتوبر حدائق الأهرام""".split())
PLACE_HINTS=('مدينة','حي ','شارع','منطقة','مركز','قرية','مصنع','مخزن','أرض','ارض','ميناء')

def is_place(value):
    """A place is a known governorate, city or district, or an answer that names one.
    Anything else, a condition word or a material phrase, is not a place."""
    v=(value or '').strip()
    if not v:return False
    if any(t in EG_PLACES for t in re.split(r'[\s،,.:;\-/()]+',v) if t):return True
    if any(h in v for h in PLACE_HINTS):return True
    return False

FIELD_WORDS={'condition_detected':('حالة','حالته','حالتها'),
             'quantity_value':('كمية','الكمية','كام كيلو','وزن'),
             'location':('مكان','المكان','موقع','فين'),
             'material_canonical':('خامة','الخامة','مادة','المادة')}
SLOT_KEY={'condition':'condition_detected','quantity':'quantity_value','location':'location',
          'material':'material_canonical'}


def bad_phrasing(text, slot, known=None):
    """Reject wordings that break the house rules: robot tell, a price question, or
    asking again for a field the seller already answered."""
    if not text: return True
    if any(w in text for w in BAD_ADDRESS): return True
    if slot != 'asking' and any(w in text for w in ('سعر','السعر','بكام','جنيه')): return True
    for key, words in FIELD_WORDS.items():
        if key == SLOT_KEY.get(slot): continue
        if known and known.get(key) and any(w in text for w in words): return True
    return False


class Reply(str):
    def __new__(cls,text,buttons=None):
        obj=str.__new__(cls,text);obj.buttons=buttons or [];obj.parse_mode='HTML';return obj
    def telegram(self):
        out={'text':str(self),'parse_mode':'HTML'}
        if self.buttons:out['reply_markup']={'inline_keyboard':self.buttons}
        return out

@dataclass
class State:
    text:str=''
    fields:dict=field(default_factory=dict)
    raw:dict=field(default_factory=dict)
    pending:str=''
    voice:str=''
    updated:float=0
    phone:str=''
    contact_done:bool=False
    proposal:dict=field(default_factory=dict)
    price:dict=field(default_factory=dict)
    grade:str=None
    asking:float=None
    confirmed:bool=False
    last_text:str=''
    turns:list=field(default_factory=list)
    draft_note:str=''
    revision:str=field(default_factory=lambda:uuid.uuid4().hex[:8])

class ProposalConversation:
    def __init__(self):self.sessions={};self.search=None
    def _buttons(self,state,rows):
        return [[{'text':label,'callback_data':'ad:'+state.revision+':'+action} for label,action in row] for row in rows]
    def _reply(self,state,text,rows=()):return Reply(text,self._buttons(state,rows))
    def photo(self,chat_id,result=None):
        """A photo was sent. Show the hint text as is. Never touch the draft fields: the seller confirms the material in text."""
        old=self.sessions.get(chat_id)
        state=old if old and time.monotonic()-old.updated<1800 else State()
        state.updated=time.monotonic();self.sessions[chat_id]=state
        state.pending='material'
        msg=(result or {}).get('message_ar') if isinstance(result,dict) else None
        if not msg or (result or {}).get('status') in ('disabled','error'):
            return self._reply(state,'مش قادر أفحص الصور دلوقتي. اكتب الخامة في رسالة، زي: نحاس خردة أو طوب أحمر.')
        return self._reply(state,msg+'\nاكتب الخامة في رسالة عشان أكمل الإعلان.')

    def voice_preview(self,chat_id,transcript):
        old=self.sessions.get(chat_id)
        state=old if old and time.monotonic()-old.updated<1800 else State()
        state.voice=transcript;state.updated=time.monotonic();self.sessions[chat_id]=state
        return self._reply(state,'🎙 '+escape(transcript)+'\n\nسمعته صح؟',[[('أيوه، كمّل','voice_yes'),('هكتب التصحيح','voice_edit')]])
    def _ask(self,state,slot,force=False):
        # A slot already asked is never asked again in the same conversation: the flow must
        # not loop back and re-ask a field the seller has already answered. An explicit
        # edit of that field passes force=True.
        asked=getattr(state,'asked_slots',None)
        if not isinstance(asked,set):asked=set();state.asked_slots=asked
        key=SLOT_KEY.get(slot)
        filled=bool(state.fields.get(key)) if key else bool(getattr(state,'contact_done',False))
        if slot in asked and not force and filled:return self._next(state)
        asked.add(slot)
        state.pending=slot
        text={'material':'الخامة إيه بالتحديد؟ زي حديد تسليح أو نحاس خردة.',
              'quantity':'الكمية قد إيه وبأي وحدة؟',
              'condition':'حالتها إيه؟',
              'location':'الخامة موجودة فين؟',
              'phone':'تحب تحط رقم تواصل في الإعلان؟ ابعته أو اختار من غير رقم.',
              'title':'اكتب العنوان اللي تفضله.',
              'description':'اكتب الوصف الجديد.',
              'asking':'اكتب السعر الإجمالي بالجنيه اللي تحب تعرضه، أو اختار اقتراح النموذج.'}[slot]
        # Natural Egyptian-Arabic wording from the free Groq model; the canned line is the fallback.
        known={k:v for k,v in (state.fields or {}).items() if v and k not in ('quantity_raw','material_raw')}
        cache=getattr(state,'ask_phrasing',None)
        if not isinstance(cache,dict):cache={};state.ask_phrasing=cache
        try:
            phrased=cache.get(slot)
            if not phrased:
                phrased=converse(getattr(state,'last_text',''),known,slot,getattr(state,'turns',[]),text)
                if phrased and not bad_phrasing(phrased,slot,known):cache[slot]=phrased
            # A slot asked twice reuses the wording already used: no second network call
            # for the same question, and the seller never sees two different phrasings.
            if phrased and not bad_phrasing(phrased,slot,known):
                state.turns=(getattr(state,'turns',[]) or [])+[{'role':'assistant','text':phrased}];text=escape(phrased)
        except ProviderUnavailable:pass
        rows=[]
        if slot=='condition':rows=[[('جديد','set_new'),('مستعمل','set_used'),('خردة','set_scrap')]]
        if slot=='phone':rows=[[('من غير رقم','skip_phone')]]
        if slot=='asking':rows=[[('اقتراح النموذج','suggested_price')]]
        return self._reply(state,text,rows)
    def _next(self,state):
        e=state.fields
        if not e.get('material_canonical'):return self._ask(state,'material')
        if not e.get('quantity_value') or not e.get('quantity_unit'):return self._ask(state,'quantity')
        if not e.get('condition_detected'):return self._ask(state,'condition')
        if not e.get('location') and not e.get('location_skipped'):return self._ask(state,'location')
        if not state.contact_done:return self._ask(state,'phone')
        state.pending=''
        return self._generate(state)
    def _compose_source(self,state):
        e=state.fields
        pieces=[str(e.get('quantity_raw') or e.get('quantity_value') or ''),str(e.get('quantity_unit') or ''),
                str(e.get('material_raw') or ''),str(e.get('condition_detected') or ''),str(e.get('location') or '')]
        if state.grade:pieces.append(state.grade)
        # Keep declared non-contact attributes when changing a core field.
        for key,values in state.raw.items():
            if key not in {'MATERIAL','QUANTITY','UNIT','LOCATION','CONDITION','PHONE','PHONE_NUMBER','PRICE','CURRENCY'}:
                pieces.extend(values)
        return ' '.join(x for x in pieces if x)
    def _begin(self,state,text):
        state.last_text=text;state.turns=(getattr(state,'turns',[]) or [])+[{'role':'user','text':text}]
        state.proposal={};state.price={};state.asking=None;state.confirmed=False
        contact=phone_from(text)
        # Contact never goes to the language provider or quantity extractor.
        source=PHONE.sub('',text.translate(AR_DIGITS))
        if contact:source=re.sub(r'(?:للتواصل|للاتصال|واتساب|تليفون|هاتف|رقم\s*(?:التواصل|الموبايل|الهاتف|التليفون)?)\s*[:：]?\s*$','',source).strip()
        result=analyze_ad_cached(source);e=result['entities'];raw=result['raw_entities']
        # One conversation builds one offer. Two lots in one message would silently become
        # one ad with the other lot dropped, so say so instead of picking the first lot.
        numeric_lots=re.findall(r'(?:\d+(?:\.\d+)?|خمسين|عشرين|تلاتين|ثلاثين)\s*(?:طن|كيلو|كجم|لوح|شيكارة|متر)',source)
        if (len(set(raw.get('MATERIAL',[])))>1 or len(set(raw.get('QUANTITY',[])))>1
                or len(set(raw.get('LOCATION',[])))>1 or len(numeric_lots)>1):
            state.pending='restart'
            return self._reply(state,'خلّينا في عرض واحد. ابعت خامة واحدة بكمية ومكان واحد.')
        # A short, item-level ad is still an offer: keep what we extracted and ask for the
        # missing field one at a time instead of rejecting the whole message.
        if not (e.get('material_canonical') or e.get('quantity_value') or e.get('location')):
            state.pending='restart'
            return self._reply(state,'مش لاقي عرض واضح في الرسالة دي. اكتب الخامة والكمية، زي: ٣٠ طن حديد تسليح في القاهرة.')
        state.text=source;state.fields=e.copy();state.raw=raw;state.material_tries=0
        # A family word (حديد، خشب) is not a listing material: the price reference cannot
        # price it and nothing later confirms it. Ask for the specific material on the first
        # message and keep the quantity, condition and place already given.
        if state.fields.get('material_assumed_generic'):
            state.fields.update(material_canonical=None,material_raw=None,material_assumed_generic=False)
            state.grade=None
        # A place lifted out of the ad text gets the same test as an answer to the question:
        # a phrase like "أماكن عامة ومعروفة" is not a place, so it is cleared and asked for.
        if state.fields.get('location') and not is_place(state.fields['location']):
            state.fields['location']=''
        state.phone=contact or '';state.contact_done=bool(contact)
        if state.fields.get('material_canonical'):
            state.grade=grade_from_text(state.fields['material_canonical'],state.fields.get('condition_detected'),source)
        match=re.search(r'(?:بإجمالي|باجمالي|إجمالي|اجمالي|الإجمالي|الاجمالي)\s*(?:السعر\s*)?[:：]?\s*(\d{1,12}(?:\.\d{1,2})?)\s*(?:جنيه|ج\.م)(?!\w)',source)
        if match and float(match.group(1))>0:state.asking=float(match.group(1))
        return self._next(state)
    def _apply(self,state,slot,text):
        state.last_text=text;state.turns=(getattr(state,'turns',[]) or [])+[{'role':'user','text':text}]
        e=state.fields
        if slot=='phone':
            if text in SKIP:state.phone='';state.contact_done=True
            else:
                phone=phone_from(text)
                if not phone:return self._reply(state,'ابعت رقم موبايل مصري صحيح، أو اختار من غير رقم.',[[('من غير رقم','skip_phone')]])
                state.phone=phone;state.contact_done=True
            state.confirmed=False
            if state.proposal:return self._card(state)
            return self._next(state)
        if slot in ('title','description'):
            if not 1<=len(text)<= (100 if slot=='title' else 700):return self._reply(state,'اختصره شوية واكتب النص تاني.')
            if not state.proposal:return self._next(state)
            material,_=map_material(text);condition=detect_condition(text)
            revised=analyze_ad_cached(text)['entities']
            conflicts=(revised.get('location') and revised['location']!=e['location']) or (revised.get('quantity_value') and (revised['quantity_value']!=e['quantity_value'] or revised.get('quantity_unit')!=e['quantity_unit']))
            if conflicts:return self._reply(state,'التعديل بيغيّر المكان أو الكمية. عدّل التفاصيل الأول عشان السعر يفضل مناسب.',[[('تعديل التفاصيل','edit')]])
            if (material and material!=e['material_canonical']) or (condition and condition!=e['condition_detected']):
                return self._reply(state,'التعديل بيغيّر الخامة أو الحالة. عدّل التفاصيل الأول عشان السعر يفضل مناسب.',[[('تعديل التفاصيل','edit')]])
            # A manual edit is displayed as the user's edit, never passed off as a model claim.
            state.proposal[slot]=text;state.confirmed=False
            return self._card(state)
        if slot=='asking':
            value=text.translate(AR_DIGITS).replace(',','').replace('٬','')
            match=re.fullmatch(r'\s*(\d{1,12}(?:\.\d{1,2})?)\s*(?:جنيه|ج\.م)?\s*',value)
            if not match or float(match.group(1))<=0:return self._reply(state,'اكتب الإجمالي بالجنيه كرقم موجب، من غير سعر للطن أو الكيلو.')
            state.asking=float(match.group(1));state.confirmed=False
            return self._card(state)
        if slot=='condition':
            value=detect_condition(text)
            if not value:
                # The seller answered, we just could not map it: ask once more, then keep their words.
                state.cond_tries=getattr(state,'cond_tries',0)+1
                if state.cond_tries<2:return self._reply(state,'اختار حالة واحدة واضحة.',[[('جديد','set_new'),('مستعمل','set_used'),('خردة','set_scrap')]])
                value=re.sub(r'\s+',' ',text.strip())[:20]
            e['condition_detected']=value
            if e.get('material_canonical')=='حديد تسليح' and value=='هالك' and e.get('material_assumed_generic'):
                e.update(material_canonical='حديد خردة',material_raw='حديد خردة',material_assumed_generic=False)
        elif slot=='location':
            value=value_only(text,'location').strip()
            value=re.sub(r'^(?:المكان|موجودة?|الخامة|في|فى)\s*[:：]?\s*','',value).strip()
            if value in {'تمام','ماشي','نعم','لا','اه','أه','اوكي','شكرا','شكرًا'} or not re.fullmatch(r'[ء-يA-Za-z][ء-يA-Za-z0-9٠-٩\s،,.\-/]{1,90}',value) or any(x in value for x in ('مش عارف','معرفش','أي مكان','اي مكان','فين','كام','ازاي','؟')):
                return self._reply(state,'اكتب المدينة أو المنطقة اللي الخامة موجودة فيها.')
            if not is_place(value):
                # Only a real place may land in the place slot. A material phrase or a
                # condition word is a miss, not an answer: ask once more, never store it.
                state.place_tries=getattr(state,'place_tries',0)+1
                if state.place_tries<3:
                    return self._reply(state,'ده مش مكان. اكتب المحافظة أو المدينة أو المنطقة، زي الجيزة أو مدينة نصر.')
                # Three misses: carry on without a place rather than put a wrong one in the card.
                value='';e['location_skipped']=True
            e['location']=value
        elif slot=='quantity':
            q,u=parse_quantity(text)
            if q and not u and e.get('quantity_unit'):u=e['quantity_unit']
            if u and not q and e.get('quantity_value'):q=e['quantity_value']
            if not q or not u:return self._reply(state,'اكتب الكمية والوحدة مع بعض، زي ٣٠ طن أو ٥٠ كيلو.')
            e.update(quantity_raw=f'{q:g}',quantity_value=q,quantity_unit=u)
        elif slot=='material':
            result=analyze_ad_cached(text);incoming=result['entities']
            material,assumed=map_material(text)
            if not material:
                # The seller named a real item in their own words (a machine, a product, a word
                # the vocabulary does not know). Accept it on the FIRST miss as an unconfirmed
                # label and never ask the same question twice. Only a junk answer (a refusal, a
                # question, a bare acknowledgement) gets one clarified retry.
                label=value_only(text,'material')[:40]
                junk=(len(label)<3) or any(x in label for x in ('مش عارف','معرفش','مش متأكد','ايه','إيه','؟','?')) or label in {'تمام','ماشي','نعم','لا','اه','أه','اوكي','شكرا','شكرًا'}
                if junk and getattr(state,'material_tries',0)<1:
                    state.material_tries=1
                    return self._reply(state,'اكتب الخامة في كلمة واحدة، زي: حديد تسليح أو نحاس خردة.')
                e.update(material_canonical=label,material_raw=label,material_assumed_generic=True)
                state.grade=None
                state.text=self._compose_source(state);state.proposal={};state.price={};state.confirmed=False
                return self._next(state)
            state.material_tries=0
            # A family word (حديد، خشب، بلاستيك) is accepted and recorded as the family;
            # the price reference stays silent until the material is confirmed.
            e.update(material_canonical=material,material_raw=(incoming.get('material_raw') or text),
                     material_assumed_generic=bool(assumed))
            # If the clarifying answer supplies another missing field, keep it too.
            for key in ('quantity_raw','quantity_value','quantity_unit','condition_detected','location'):
                if incoming.get(key) is not None and not e.get(key):e[key]=incoming[key]
            state.grade=grade_from_text(material,e.get('condition_detected'),text)
        if e.get('material_canonical') and not e.get('material_assumed_generic'):e['material_raw']=e['material_canonical']
        state.text=self._compose_source(state);state.proposal={};state.price={};state.confirmed=False
        return self._next(state)
    def _generate(self,state):
        e=state.fields
        facts={k:e.get(k) for k in ('material_canonical','material_raw','quantity_raw','quantity_value','quantity_unit','condition_detected','location')}
        facts['price_mentions']=[];facts['currency_mentions']=[]
        # The seller's own words across turns are the source the draft may quote from.
        # Only what the draft needs: the seller's own ad text and the message being answered.
        # The rest of the conversation already lives in the compact extracted facts.
        user_texts=[t.get('text','') for t in (getattr(state,'turns',[]) or []) if t.get('role')=='user']
        if state.text and (not user_texts or user_texts[-1]!=state.text):user_texts.append(state.text)
        original=user_texts[0] if len(user_texts)<2 else user_texts[0]+' '+user_texts[-1]
        used_model=True
        state.draft_note=''
        try:proposal=_draft_with_deadline(original,facts)
        except ProviderUnavailable as first:
            used_model=False
            # One attempt only: the chain already retried a rate limit, and a second pass
            # doubled the wait for a card. The local draft is good enough to answer with.
            proposal=self._facts_draft(state,facts)
            state.draft_note='الصياغة دي مكتوبة من تفاصيلك عشان تفضل مطابقة لتفاصيلك.'
            _draft_reason('fallback_provider','%s'%(first,))
        generated=proposal['title']+' '+proposal['description']
        generated_material,_=map_material(generated);generated_condition=detect_condition(generated)
        confirmed=not e['material_assumed_generic']
        # An unconfirmed label is the seller's own phrase, so the model draft will never
        # repeat it verbatim: compare it only when the material is confirmed.
        material_ok=(not confirmed) or generated_material==e['material_canonical']
        condition_ok=(not generated_condition) or generated_condition==e['condition_detected']
        place=e['location'] or ''
        location_ok=(not place) or (place in generated) or (place.split()[0] in generated)
        if not (material_ok and condition_ok and location_ok) or (proposal.get('consistency')=='conflict' and confirmed):
            # Never dead-end on the model's own draft: fall back to the facts-only text.
            bad=[name for name,ok in (('material',material_ok),('condition',condition_ok),('location',location_ok)) if not ok]
            if proposal.get('consistency')=='conflict' and confirmed:bad.append('conflict')
            _draft_reason('fallback_consistency','consistency:'+','.join(bad or ['unknown']))
            proposal=self._facts_draft(state,facts);used_model=False
            state.draft_note='الصياغة دي مكتوبة من تفاصيلك عشان تفضل مطابقة لتفاصيلك.'
        # model_ok means the model's own text is what the card shows; a local draft that
        # passes the gates is facts_ok. Counting them together hid the real split.
        key='model_ok' if used_model else 'facts_ok'
        DRAFT_STATS[key]=DRAFT_STATS.get(key,0)+1
        state.proposal=proposal
        state.price=estimate_reference(e['material_canonical'],e['condition_detected'],e['location'],e['quantity_value'],
                                      quantity_unit=e['quantity_unit'],grade=state.grade,material_confirmed=not e['material_assumed_generic'])
        state.pending=''
        return self._card(state)
    def _facts_draft(self,state,facts):
        """Local draft from the extracted fields only, for when the free LLM is unavailable.
        Several shapes, rotated, so a rate-limited card still reads like a seller wrote it."""
        condition={'هالك':'خردة'}.get(facts.get('condition_detected'),facts.get('condition_detected') or '')
        material=facts.get('material_raw') or facts.get('material_canonical') or ''
        qty=(f"{facts.get('quantity_value'):g} {facts.get('quantity_unit') or ''}".strip()
             if facts.get('quantity_value') else '')
        shown=condition if (condition and condition not in material) else ''
        place=(facts.get('location') or '').strip()
        if place and (detect_condition(place) or place in ('مستعمل','جديد','خردة','هالك','تالف','مكسر')):
            place=''
        parts={'qty':qty,'material':material,'condition':shown,'place':place}
        turn=_FALLBACK_TURN['n']; _FALLBACK_TURN['n']=turn+1
        title=_fill_shape(_FALLBACK_TITLES,parts,turn) or ' '.join(x for x in (qty,material,condition) if x)
        description=_fill_shape(_FALLBACK_BODIES,parts,turn)
        if not description:
            description=' '.join(x for x in (material,shown,qty) if x).strip()
            if parts['place']:description+='، موجود في '+parts['place']
            description=description.rstrip(' .،')+'.'
        return {'title':title[:70].strip() or material,'description':description[:350].strip(),'evidence':[],
                'issues':['الصياغة دي مبنية على التفاصيل اللي كتبتها بس، من غير صياغة من الموديل.'],'consistency':'uncertain'}

    def _card(self,state):
        state.pending='';state.revision=uuid.uuid4().hex[:8]
        e=state.fields;p=state.price;proposal=state.proposal
        condition={'هالك':'خردة'}.get(e['condition_detected'],e['condition_detected'])
        out='📦 <b>'+escape(proposal['title'])+'</b>\n\n'+escape(proposal['description'])
        if getattr(state,'draft_note',''):out+='\n<i>'+escape(state.draft_note)+'</i>'
        facts_line=[escape(f"{e['quantity_value']:g} {e['quantity_unit']}"),escape(condition)]
        if e.get('location'):facts_line.insert(0,'📍 '+escape(e['location']))
        out+='\n\n'+'  ·  '.join(x for x in facts_line if x)
        if state.phone:out+='\n📞 <code>'+escape(state.phone)+'</code>'
        if state.asking is not None:
            amount=f'{state.asking:,.2f}'.rstrip('0').rstrip('.')
            out+='\n\n💰 <b>السعر المحدد منك: '+amount+' جنيه إجمالي</b>'
        if p.get('supported'):
            unit=p['price_unit'];unit_label={'طن':'للطن','كيلو':'للكيلو','متر مكعب':'للمتر المكعب','ألف':'لكل ألف'}.get(unit,'لكل '+unit)
            if state.asking is None:out+=f"\n\n💰 <b>وسيط الأسعار المنشورة: {p['fair_total_price_egp']:,.0f} جنيه إجمالي</b>"
            else:out+=f"\nوسيط الأسعار المنشورة: {p['fair_total_price_egp']:,.0f} جنيه إجمالي"
            out+=f"\n{p['fair_unit_price_egp']:,.0f} جنيه {escape(unit_label)}"
            note='مرجع أسعار منشورة، مش سوق مباشر'
            when=format_as_of(p.get('as_of'))
            if when:note+=' · الأسعار منشورة في '+when
            band=p.get('band') or {}
            if len(band.get('sources') or [])==1:note+=' · مصدر واحد'
            if p.get('grade_is_default') and p.get('grade_used'):note+=' · درجة افتراضية: '+str(p['grade_used'])
            elif p.get('grade_used'):note+=' · '+str(p['grade_used'])
            out+='\n<i>'+escape(note)+'</i>'
        else:
            reason=str(p.get('reason',''))
            note='محتاج بيانات أنسب عشان أقترح سعر موثوق.'
            if 'unit' in reason:note='مفيش تقدير للوحدة دي، ومش هفترض وزنها.'
            elif 'condition' in reason:note='مفيش بيانات كفاية للحالة دي.'
            elif 'range' in reason:note='التقدير خارج نطاق الأسعار المرصودة، فمش هعرضه.'
            out+='\n\n💰 <b>السعر المقترح: غير متاح</b>\n'+note
        if state.confirmed:out+='\n\n✓ <b>تم اعتماد النسخة هنا فقط.</b>'
        rows=[[('✏️ تعديل','edit'),('✓ اعتماد النسخة','confirm')],[('＋ إعلان جديد','new')]]
        return self._reply(state,out,rows)
    def callback(self,chat_id,data):
        state=self.sessions.get(chat_id)
        if not state or time.monotonic()-state.updated>1800:
            return Reply('الجلسة خلصت. ابعت وصف الخامة نبدأ من جديد.')
        parts=data.split(':',2) if isinstance(data,str) else []
        if len(parts)!=3 or parts[0]!='ad' or parts[1]!=state.revision:
            return Reply('استخدم الأزرار في آخر رسالة.')
        action=parts[2];state.updated=time.monotonic()
        if action=='new':
            self.sessions[chat_id]=State(updated=time.monotonic())
            return Reply('ابعت وصف الخامة الجديدة.')
        if action=='voice_edit':state.voice='';return Reply('اكتب التصحيح، وأنا أكمّل من التفاصيل اللي عندي.')
        if action=='voice_yes':
            if not state.voice:return Reply('الفويس اتراجع بالفعل. كمّل من آخر رسالة.')
            text=state.voice;state.voice=''
            if state.pending in ('material','quantity','condition','location','phone','title','description','asking'):return self._apply(state,state.pending,text)
            return self._begin(state,text)
        if action=='skip_phone' and state.pending=='phone':return self._apply(state,'phone','بدون رقم')
        if action in ('set_new','set_used','set_scrap') and state.pending=='condition':
            return self._apply(state,'condition',{'set_new':'جديد','set_used':'مستعمل','set_scrap':'خردة'}[action])
        if action=='retry' and state.pending=='retry':return self._next(state)
        if action=='confirm' and state.proposal:
            state.confirmed=True;return self._card(state)
        if action=='edit':
            rows=[[(label,'edit_'+slot) for slot,label in [('material','الخامة'),('quantity','الكمية'),('condition','الحالة')]],
                  [(label,'edit_'+slot) for slot,label in [('location','المكان'),('phone','التواصل'),('asking','السعر')]],
                  [('العنوان','edit_title'),('الوصف','edit_description')]]
            return self._reply(state,'تحب تعدّل إيه؟',rows)
        if action.startswith('edit_') and action[5:] in SLOT_LABELS:return self._ask(state,action[5:],force=True)
        if action=='suggested_price' and state.pending=='asking':state.asking=None;return self._card(state)
        return self._reply(state,'كمّل من آخر سؤال أو اختار تعديل.',[[('تعديل','edit'),('إعلان جديد','new')]])
    def reply(self,chat_id,text):
        if not isinstance(text,str) or not text.strip():return Reply('ابعت نص أو فويس عربي. الصور مش متاحة دلوقتي.')
        text=text.strip()
        if len(text)>1500:return Reply('اختصر الوصف لأقل من ١٥٠٠ حرف.')
        if text.startswith('/start') or text=='/help':self.sessions.pop(chat_id,None);return Reply(escape(WELCOME))
        if text in ('/about','مساعدة'):return Reply(escape(ABOUT))
        if text in ('/reset','ابدأ من جديد','ابدا من جديد'):self.sessions.pop(chat_id,None);return Reply('ابعت وصف الخامة الجديدة.')
        if text.startswith('/search'):
            if self.search is None:
                from telegram_demo.conversation import Conversation
                self.search=Conversation()
            return Reply(escape(self.search.reply(chat_id,text)))
        now=time.monotonic();state=self.sessions.get(chat_id)
        if not state or now-state.updated>1800:state=State()
        state.updated=now;self.sessions[chat_id]=state
        if state.voice:
            if text in CONFIRM:return self.callback(chat_id,'ad:'+state.revision+':voice_yes')
            state.voice=''
        if text.startswith('/price'):text=text[len('/price'):].strip()
        if state.pending in SLOT_LABELS:return self._apply(state,state.pending,text)
        if state.pending=='retry':return self._next(state)
        if state.proposal:
            if text in CONFIRM:state.confirmed=True;return self._card(state)
            incoming=analyze_ad(PHONE.sub('',text.translate(AR_DIGITS)))['entities']
            if incoming.get('material_canonical') and incoming['material_canonical']!=state.fields.get('material_canonical'):
                # A different material is a new ad: the previous proposal, phone and asking
                # price must not leak into it. Same-material sentences stay edits.
                self.sessions[chat_id]=State(updated=now)
                return self._begin(self.sessions[chat_id],text)
            if incoming.get('material_raw') and incoming.get('quantity_value'):
                # A full sentence after a card is an edit of the same ad, never a silent
                # reset: wiping the fields here is what made the flow re-ask the material
                # and the phone for an ad it had already finished.
                for key,value in incoming.items():
                    if value and key in state.fields:state.fields[key]=value
                state.confirmed=False;state.place_tries=0
                return self._generate(state)
            return self._reply(state,'تحب تعدّل إيه في الإعلان؟',[[('تعديل','edit'),('إعلان جديد','new')]])
        return self._begin(state,text)
