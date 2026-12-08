"""Intent routing: deterministic rules first, the model only for what the rules miss.

Two rules hold everywhere in this module:

* a parameter is only ever set from words the account actually sent, or from the model's reading
  of those words, never from a default and never from a search result. A missing parameter is a
  question, not a guess;
* the model may only pick a name that is in the registry for this account, and may only fill
  parameters that action declares. Anything else is dropped before it reaches the flow.

The model is not consulted for a message that does not look like a command, so a buyer's search
sentence never leaves the deterministic path.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

from .registry import Account, Action, Registry, ROLE_AR, ROLE_NAMES, roles_ar

UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_DIACRITICS = re.compile(r"[\u0617-\u061a\u064b-\u0652\u0670\u0640]")

# A message has to look like an instruction before the model is asked about it.
COMMAND_VERBS = (
    "اعمل", "ضيف", "اضف", "عدل", "غير", "حدث", "امسح", "احذف", "ارشف", "اقفل", "اوقف", "وقف",
    "وافق", "الغي", "اعزم", "ادعو", "انشر", "سجل", "خلي", "شيل", "اشيل", "نزل", "طلع",
    "create", "add", "update", "change",
    "edit", "delete", "archive", "approve", "cancel", "invite", "pause",
)

# verb ... noun patterns, written in the normalised form produced by normalise()
_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("create_listing", (
        r"\b(?:اعمل|ضيف|اضف|انشئ|انشر|سجل|create|add)\b[^.]{0,20}\b(?:اعلان|listing)\b",
    )),
    ("update_listing", (
        r"\b(?:غير|عدل|حدث|update|change|edit)\b[^.]{0,30}\b(?:سعر|السعر|كميه|الكميه|وصف|الوصف|اعلان|listing)\b",
    )),
    ("archive_listing", (
        r"\b(?:امسح|احذف|ارشف|اقفل|delete|archive)\b[^.]{0,30}\b(?:اعلان|الاعلان|listing)\b",
    )),
    ("pause_listing", (
        r"\b(?:اوقف|وقف|اعلق|pause)\b[^.]{0,25}\b(?:اعلان|الاعلان|listing)\b",
    )),
    ("approve_purchase_request", (
        r"\b(?:وافق|approve)\b[^.]{0,25}\b(?:طلب|الطلب|request)\b",
    )),
    ("cancel_purchase_request", (
        r"\b(?:الغي|الغى|cancel)\b[^.]{0,25}\b(?:طلب|الطلب|request)\b",
    )),
    ("create_purchase_request", (
        r"\b(?:طلب\s+شراء|purchase\s+request)\b",
    )),
    ("invite_member", (
        r"\b(?:اعزم|ادعو|دعوه|invite)\b",
    )),
    ("create_category", (
        r"\b(?:ضيف|اضف|اعمل|create|add)\b[^.]{0,20}\b(?:تصنيف|فئه|category)\b",
    )),
    ("update_category", (
        r"\b(?:عدل|غير|update|change)\b[^.]{0,20}\b(?:تصنيف|فئه|category)\b",
    )),
    ("delete_category", (
        r"\b(?:امسح|احذف|delete)\b[^.]{0,20}\b(?:تصنيف|فئه|category)\b",
    )),
    ("list_categories", (
        r"\b(?:التصنيفات|تصنيفات|الفئات|categories)\b",
    )),
    ("whoami", (
        r"\b(?:بياناتي|حسابي|دوري|صلاحياتي|whoami|my\s+account)\b",
    )),
)

# "do something to the listing" without saying what: one question, not a guess.
_AMBIGUOUS = re.compile(
    r"\b(?:اعمل|عدل|غير|do|change)\b[^.]{0,12}\b(?:حاجه|اي\s+حاجه|something)\b[^.]{0,20}\b(?:الاعلان|اعلان|listing)\b"
)
_AMBIGUOUS_CHOICES = ("update_listing", "archive_listing")

PRICE_RE = re.compile(r"(?:السعر|سعر)\D{0,15}(\d+(?:[.,]\d+)?)")
QUANTITY_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:طن|كجم|كيلو|كيلوجرام|كيلو\s*جرام|متر|لوح|قطعه|قطعة)")
REQUEST_QTY_RE = re.compile(r"(?:كميه|الكميه|كمية)\D{0,12}(\d+(?:[.,]\d+)?)")

_ROLE_WORDS = (
    ("بائع", "SELLER"), ("مشتري", "BUYER"), ("ادمن", "ADMIN"), ("صاحب", "OWNER"),
    ("دعم", "SUPPORT_TEAM"), ("ادمن المنصه", "SITE_ADMIN"),
    ("seller", "SELLER"), ("buyer", "BUYER"), ("admin", "ADMIN"), ("owner", "OWNER"),
)

FIELD_ALIASES = {
    "price": ("سعر", "السعر", "price"),
    "totalQuantity": ("كميه", "الكميه", "كمية", "quantity"),
    "minimumOrderQuantity": ("اقل كميه", "minimum"),
    "title": ("عنوان", "العنوان", "title"),
    "description": ("وصف", "الوصف", "description"),
    "unit": ("وحده", "الوحده", "unit"),
    "condition": ("حاله", "الحاله", "condition"),
    "city": ("مدينه", "المدينه", "city"),
    "governorate": ("محافظه", "المحافظه", "governorate"),
    "fullAddress": ("العنوان بالتفصيل",),
    "shippingResponsibility": ("شحن", "الشحن"),
    "storageRequirements": ("تخزين", "التخزين"),
    "defects": ("عيوب", "العيوب"),
}

_TRUE_WORDS = ("اه", "ايوه", "نعم", "true", "yes", "1", "مفعل")
_FALSE_WORDS = ("لا", "لأ", "false", "no", "0", "مقفول")


def normalise(text: str) -> str:
    """Lowercase, drop diacritics and tatweel, unify alef/ya/ta-marbuta, keep digits and spaces."""
    out = (text or "").translate(_AR_DIGITS).lower()
    out = _DIACRITICS.sub("", out)
    out = out.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    out = out.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    out = re.sub(r"[^\w\s\u0600-\u06ff.@+-]", " ", out)
    return re.sub(r"\s+", " ", out).strip()


def looks_like_command(text: str) -> bool:
    norm = normalise(text)
    return any(verb in norm for verb in COMMAND_VERBS)


def coerce_value(spec: Mapping[str, Any], raw: Any) -> Any:
    """Turn what the account said into the value the route expects, or None if it does not fit."""
    kind = spec.get("type")
    if kind == "number":
        if isinstance(raw, bool):
            return None
        if isinstance(raw, (int, float)):
            value = float(raw)
        else:
            cleaned = str(raw).translate(_AR_DIGITS).replace("٬", "").replace(",", "").strip()
            match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
            if not match:
                return None
            value = float(match.group(0))
        minimum = spec.get("min")
        if minimum is not None and value < float(minimum):
            return None
        return value
    if kind == "uuid":
        match = UUID_RE.search(str(raw))
        return match.group(0) if match else None
    if kind == "email":
        match = EMAIL_RE.search(str(raw))
        return match.group(0) if match else None
    if kind == "enum":
        values = [str(v) for v in spec.get("values") or ()]
        text = str(raw).strip()
        for value in values:
            if text.lower() == value.lower():
                return value
        norm = normalise(text)
        for word, mapped in _ROLE_WORDS:
            if mapped in values and word in norm:
                return mapped
        for value in values:
            if normalise(value) and normalise(value) in norm:
                return value
        return None
    if kind == "boolean":
        norm = normalise(str(raw))
        if any(word in norm for word in _TRUE_WORDS):
            return True
        if any(word in norm for word in _FALSE_WORDS):
            return False
        return None
    text = str(raw).strip()
    minimum = spec.get("min_length")
    if minimum is not None and len(text) < int(minimum):
        return None
    return text or None


@dataclass
class Intent:
    action: str
    params: dict[str, Any] = field(default_factory=dict)
    missing: tuple[str, ...] = ()
    source: str = "rule"
    candidates: tuple[str, ...] = ()
    needs_field: bool = False
    field_hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "params": dict(self.params),
            "missing": list(self.missing),
            "source": self.source,
            "candidates": list(self.candidates),
            "needs_field": self.needs_field,
            "field_hint": self.field_hint,
        }


MODEL_SYSTEM = """انت بتفهم طلب مستخدم على منصة خامات وتحوّله لإجراء واحد من قائمة الإجراءات المسموحة.
قواعد ثابتة:
1. اختار action من actions بس. لو مش واضح، رجّع action فاضي وحط الاختيارات في candidates (٢ على الأكثر).
2. املأ params بالقيم اللي المستخدم قالها بس. ممنوع تخترع سعر أو كمية أو رقم إعلان أو أي قيمة.
3. لو فيه قيمة ناقصة، سيبها بره params وحط اسمها في missing. متحاولش تخمنها.
4. لو الطلب مش إجراء في القائمة، رجّع action فاضي و candidates فاضية.
رجّع JSON بس بالشكل: {"action": "...", "params": {...}, "missing": ["..."], "candidates": ["..."]}"""


class ModelIntent:
    """Asks the model to name an action, then filters its answer through the registry."""

    def __init__(self, transport: Callable[[dict], str] | None):
        self.transport = transport

    @classmethod
    def from_env(cls) -> "ModelIntent":
        from ..composer import Composer  # one key, one provider, already wired
        composer = Composer.from_env()
        return cls(composer.transport)

    def classify(self, text: str, actions: Sequence[Action]) -> dict[str, Any] | None:
        if self.transport is None or not actions:
            return None
        payload = {
            "message": text,
            "actions": [
                {"name": a.name, "what": a.summary_ar,
                 "required": list(a.required), "optional": list(a.optional)}
                for a in actions
            ],
        }
        try:
            raw = self.transport({"system": MODEL_SYSTEM,
                                  "user": json.dumps(payload, ensure_ascii=False)})
        except Exception:
            return None
        return _parse_model_answer(raw)


def _parse_model_answer(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, Mapping):
        return None
    action = data.get("action")
    candidates = [str(c) for c in (data.get("candidates") or []) if isinstance(c, str)]
    params = data.get("params") if isinstance(data.get("params"), Mapping) else {}
    missing = [str(m) for m in (data.get("missing") or []) if isinstance(m, str)]
    if not action and not candidates:
        return None
    return {"action": str(action) if action else None, "params": dict(params),
            "missing": missing, "candidates": candidates}


def _field_in_text(action: Action, norm: str) -> str | None:
    """Which declared field the message names, when it names one: the question follows it."""
    for param in action.any_of:
        for alias in FIELD_ALIASES.get(param, ()):
            wanted = normalise(alias)
            if wanted and wanted in norm:
                return param
    return None


class Router:
    def __init__(self, registry: Registry, model: ModelIntent | None = None,
                 find_listing: Callable[[str], Sequence[str]] | None = None):
        self.registry = registry
        self.model = model
        self.find_listing = find_listing
        self._compiled = tuple(
            (name, tuple(re.compile(pattern) for pattern in patterns))
            for name, patterns in _RULES
        )

    # -- entry point -------------------------------------------------------
    def route(self, text: str, account: Account) -> Intent | None:
        norm = normalise(text)
        if not norm:
            return None

        if _AMBIGUOUS.search(norm):
            choices = tuple(n for n in _AMBIGUOUS_CHOICES
                            if self.registry.get(n) and self.registry.get(n).accepts_role(account.roles))
            if choices:
                return Intent(action="", candidates=choices, source="rule")

        matched = [name for name, patterns in self._compiled
                   if any(p.search(norm) for p in patterns)]
        # A category write is more specific than the plain "categories" read.
        if "list_categories" in matched and len(matched) > 1:
            matched = [m for m in matched if m != "list_categories"]

        if len(matched) > 1:
            return Intent(action="", candidates=tuple(matched), source="rule")
        if len(matched) == 1:
            return self._build(matched[0], text, norm, account, source="rule")

        if self.model is None or not looks_like_command(text):
            return None
        answer = self.model.classify(text, self.registry.for_roles(account.roles))
        if not answer:
            return None
        if not answer["action"]:
            choices = tuple(n for n in answer["candidates"]
                            if self.registry.get(n) and self.registry.get(n).accepts_role(account.roles))
            return Intent(action="", candidates=choices, source="model") if choices else None
        return self._build(answer["action"], text, norm, account, source="model", model_params=answer["params"])

    def extract(self, action: Action, text: str) -> dict[str, Any]:
        """Field and value pairs for one action, taken only from the words the account sent."""
        return self._from_text(action, text, normalise(text))

    # -- building one intent ----------------------------------------------
    def _build(self, name: str, text: str, norm: str, account: Account, *,
               source: str, model_params: Mapping[str, Any] | None = None) -> Intent | None:
        action = self.registry.get(name)
        if action is None:
            return Intent(action=name, source=source)     # e.g. pause_listing: handled as a refusal
        if not action.accepts_role(account.roles):
            return Intent(action=name, source=source)     # authorised later: refusal, not a reroute

        params = self._from_text(action, text, norm)
        if model_params:
            for param, value in model_params.items():
                if param in params or param not in action.params:
                    continue                       # never overwrite what the account said
                coerced = coerce_value(action.params[param], value)
                if coerced is not None:
                    params[param] = coerced

        missing = [p for p in action.required if p not in params]
        needs_field = False
        field_hint = None
        if action.any_of and not any(p in params for p in action.any_of):
            needs_field = True
            field_hint = _field_in_text(action, norm)
        return Intent(action=name, params=params, missing=tuple(missing), source=source,
                      needs_field=needs_field, field_hint=field_hint)

    def _from_text(self, action: Action, text: str, norm: str) -> dict[str, Any]:
        params: dict[str, Any] = {}
        # Ids are not amounts: a uuid like 4f2c9a10-... must never read as the number 4.
        clean = UUID_RE.sub(" ", norm)

        uuid = UUID_RE.search(text)
        for path_param in action.path_params():
            if uuid:
                params[path_param] = uuid.group(0)
                break

        if "listingId" in action.params and "listingId" not in params and self.find_listing:
            found = list(self.find_listing(text) or ())
            if len(found) == 1 and UUID_RE.fullmatch(str(found[0])):
                params["listingId"] = str(found[0])

        if "price" in action.params:
            match = PRICE_RE.search(clean)
            if match:
                value = coerce_value(action.params["price"], match.group(1))
                if value is not None:
                    params["price"] = value

        if "requestedQuantity" in action.params:
            match = REQUEST_QTY_RE.search(clean) or QUANTITY_RE.search(clean)
            if match:
                value = coerce_value(action.params["requestedQuantity"], match.group(1))
                if value is not None:
                    params["requestedQuantity"] = value

        if "totalQuantity" in action.params and "totalQuantity" not in params:
            match = QUANTITY_RE.search(clean)
            if match:
                value = coerce_value(action.params["totalQuantity"], match.group(1))
                if value is not None:
                    params["totalQuantity"] = value

        if "email" in action.params:
            match = EMAIL_RE.search(text)
            if match:
                params["email"] = match.group(0)

        if "roleName" in action.params:
            for word, mapped in _ROLE_WORDS:
                if word in norm and mapped in (action.params["roleName"].get("values") or ()):
                    params["roleName"] = mapped
                    break

        return params
