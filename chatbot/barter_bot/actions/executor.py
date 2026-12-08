"""Executes one authorised action against the marketplace API.

The account's token arrives with the message and is used for that call only; nothing here stores
it. A write never reaches this module unless the same account has already confirmed the draft in
the conversation: the flow owns that rule, and this module only sends what it is given.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from .registry import Account, Action

HttpCall = Callable[[str, str, dict | None, dict], tuple[int, Any]]

SUCCESS_AR = {
    "update_listing": "تم تعديل الإعلان.",
    "archive_listing": "تم أرشفة الإعلان.",
    "create_purchase_request": "تم إنشاء طلب الشراء.",
    "approve_purchase_request": "تمت الموافقة على طلب الشراء.",
    "cancel_purchase_request": "تم إلغاء طلب الشراء.",
    "invite_member": "تم إرسال الدعوة.",
    "create_category": "تم إضافة التصنيف.",
    "update_category": "تم تعديل التصنيف.",
    "delete_category": "تم حذف التصنيف.",
    "toggle_category_status": "تم تغيير حالة التصنيف.",
}


@dataclass
class Result:
    ok: bool
    message_ar: str
    status: int | None = None
    payload: Any = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "message": self.message_ar, "status": self.status}


def _urllib_http(timeout: float) -> HttpCall:
    def _call(method: str, url: str, body: dict | None, headers: dict) -> tuple[int, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            url, data=data, method=method,
            headers={"Content-Type": "application/json", "User-Agent": "barter-bot/1.0", **headers},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8", "replace")
                return response.status, _maybe_json(raw)
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", "replace")
            return err.code, _maybe_json(raw)
    return _call


def _maybe_json(raw: str) -> Any:
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {"message": raw[:400]}


def _detail(payload: Any) -> str:
    if isinstance(payload, Mapping):
        for key in ("message", "error", "detail"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:300]
    return ""


class Executor:
    def __init__(self, base_url: str | None = None, http: HttpCall | None = None,
                 timeout: float = 10.0):
        self.base_url = (base_url if base_url is not None
                         else (os.environ.get("BIKIA_API_URL") or "")).strip().rstrip("/")
        self.http = http or _urllib_http(timeout)

    @classmethod
    def from_env(cls) -> "Executor":
        return cls()

    # -- main entry --------------------------------------------------------
    def execute(self, action: Action, params: Mapping[str, Any], account: Account) -> Result:
        if action.bot_blocked == "media_upload":
            return Result(False, (
                "مش هبعت الطلب ده للسيرفر: إنشاء الإعلان في النظام محتاج ٣ لـ ١٠ صور وفيديو "
                "١ لـ ٢، والبوت مش بيعرف يرفع ملفات. المسودة اللي فوق جاهزة تتنقل في التطبيق."
            ))
        if not self.base_url:
            return Result(False, "مفيش عنوان للسيرفر متظبط، فمفيش حاجة اتبعتت.")
        if not account.token:
            return Result(False, "محتاج تسجيل دخول للحساب ده قبل ما أنفذ إجراء على بياناته.")

        body = {k: v for k, v in params.items() if k not in action.path_params()}

        for param, rule in (action.resolve or {}).items():
            if param not in params:
                continue
            resolved = self._resolve(param, rule, params[param], account)
            if isinstance(resolved, Result):
                return resolved
            body.pop(param, None)
            body[str(rule.get("into"))] = resolved

        path = action.path
        for param in action.path_params():
            value = params.get(param)
            if value is None:
                return Result(False, f"ناقص {action.label(param)}.")
            path = path.replace("{" + param + "}", urllib.parse.quote(str(value), safe=""))

        url = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {account.token}"}
        try:
            status, payload = self.http(action.method, url, body or None, headers)
        except Exception as err:                      # network, DNS, timeout
            return Result(False, (
                "الشبكة قطعت قبل ما أعرف نتيجة الطلب. مش متأكد إن الإجراء تم، "
                f"راجع السجل قبل ما تعيده ({type(err).__name__})."
            ))

        if 200 <= int(status) < 300:
            return Result(True, SUCCESS_AR.get(action.name, f"تم: {action.effects_ar}."),
                          int(status), payload)

        detail = _detail(payload)
        suffix = f" تفاصيل السيرفر: {detail}" if detail else ""
        if int(status) in (401, 403):
            return Result(False, "السيرفر رفض الإجراء على الحساب ده." + suffix, int(status), payload)
        if int(status) == 404:
            return Result(False, "مالقيتش السجل المطلوب على السيرفر." + suffix, int(status), payload)
        if int(status) in (409, 400, 422):
            return Result(False, "السيرفر رفض البيانات دي." + suffix, int(status), payload)
        if int(status) >= 500:
            return Result(False, (
                "السيرفر رجّع خطأ وأنا مش متأكد إن الإجراء تم. راجع السجل قبل ما تعيده." + suffix
            ), int(status), payload)
        return Result(False, f"رد غير متوقع من السيرفر ({status})." + suffix, int(status), payload)

    # -- reference data ----------------------------------------------------
    def _resolve(self, param: str, rule: Mapping[str, Any], value: Any, account: Account):
        """Turn a name the account said into the id the route wants, by reading the real route."""
        route = str(rule.get("route") or "")
        field_name = str(rule.get("field") or "name")
        url = f"{self.base_url}{route}"
        try:
            status, payload = self.http("GET", url, None,
                                        {"Authorization": f"Bearer {account.token}"})
        except Exception as err:
            return Result(False, f"مش قادر أقرأ البيانات المرجعية ({type(err).__name__}).")
        if not 200 <= int(status) < 300:
            return Result(False, "مش قادر أقرأ البيانات المرجعية من السيرفر.", int(status), payload)
        rows = payload
        if isinstance(payload, Mapping):
            for key in ("data", "items", "results"):
                if isinstance(payload.get(key), (list, Mapping)):
                    rows = payload[key]
                    break
        if isinstance(rows, Mapping):
            for key in ("items", "results", "categories"):
                if isinstance(rows.get(key), list):
                    rows = rows[key]
                    break
        if not isinstance(rows, list):
            return Result(False, "شكل رد البيانات المرجعية مش متوقع.")
        wanted = _norm(str(value))
        exact = [r for r in rows if isinstance(r, Mapping) and _norm(str(r.get(field_name) or "")) == wanted]
        loose = [r for r in rows if isinstance(r, Mapping) and wanted and wanted in _norm(str(r.get(field_name) or ""))]
        found = exact or loose
        if len(found) != 1:
            names = "، ".join(str(r.get(field_name)) for r in (exact or loose)[:5] if isinstance(r, Mapping))
            hint = f" الاختيارات: {names}." if names else ""
            return Result(False, f"مالقيتش «{value}» في {route} بشكل واضح.{hint}")
        return found[0].get("id")


def _norm(text: str) -> str:
    from .router import normalise
    return normalise(text)
