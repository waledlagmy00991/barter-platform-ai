"""The action flow: route, refuse, ask one question, draft, then execute on confirmation.

Three guarantees this module is responsible for:

1. A write is never sent on the first mention of it. The flow renders the exact change, stores it
   against (account, conversation), and only the same account's next message can confirm it.
2. One question at a time. When something needed is missing, the flow asks for that one thing and
   stores the half-filled intent, so the answer lands on the slot it was asked for.
3. A role that does not hold an action is refused in code, with a plain Arabic reason, before any
   request is built.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .executor import Executor, Result
from .registry import (Account, Action, ActionRefused, Registry, UnknownAction,
                       roles_ar)
from .router import Intent, Router, coerce_value, normalise

PENDING_TTL = 900.0

_CONFIRM_WORDS = ("ايوه", "ايوة", "نعم", "تمام", "موافق", "اكد", "تاكيد", "نفذ", "اعمله",
                  "اعملها", "ماشي", "يلا", "yes", "confirm", "ok")
_CANCEL_WORDS = ("لا", "لأ", "بلاش", "الغي", "الغاء", "مش عايز", "cancel", "no")

PAUSE_ABSENT_AR = (
    "مفيش إجراء إيقاف مؤقت للإعلان في النظام: الـ API مفيش فيه مسار بيحوّل حالة الإعلان لـ PAUSED. "
    "الموجود هو الأرشفة، وحالتها ARCHIVED ومش هيتعرض للمشتري، ومفيش مسار يرجّعها. "
    "تحب أأرشف الإعلان؟ (لو أيوه قول: أرشف الإعلان)"
)


@dataclass
class Pending:
    action: str
    params: dict[str, Any] = field(default_factory=dict)
    awaiting: str | None = None
    draft_text: str | None = None
    created_at: float = 0.0

    def expired(self, now: float, ttl: float) -> bool:
        return (now - self.created_at) > ttl


class DraftStore:
    """One pending draft or half-filled intent per (account, conversation). In memory only."""

    def __init__(self, ttl: float = PENDING_TTL):
        self.ttl = ttl
        self._items: dict[tuple[str, str], Pending] = {}

    def get(self, key: tuple[str, str], now: float | None = None) -> Pending | None:
        item = self._items.get(key)
        if item is None:
            return None
        if item.expired(now if now is not None else time.time(), self.ttl):
            del self._items[key]
            return None
        return item

    def put(self, key: tuple[str, str], pending: Pending, now: float | None = None) -> None:
        pending.created_at = now if now is not None else time.time()
        self._items[key] = pending

    def drop(self, key: tuple[str, str]) -> None:
        self._items.pop(key, None)


def is_confirm(text: str, button: str | None = None) -> bool:
    if button in ("confirm", "yes"):
        return True
    norm = normalise(text)
    if not norm:
        return False
    if norm in _CONFIRM_WORDS:
        return True
    return any(word in norm.split() for word in _CONFIRM_WORDS if len(word) > 2)


def is_cancel(text: str, button: str | None = None) -> bool:
    if button in ("cancel", "no"):
        return True
    norm = normalise(text)
    if not norm:
        return False
    if norm in _CANCEL_WORDS:
        return True
    return any(word in norm.split() for word in _CANCEL_WORDS)


def _reply(replies: Sequence[str], buttons: Sequence[tuple[str, str]] = (), *,
           state: str = "action", action: Mapping[str, Any] | None = None,
           intent: str | None = None, confidence: float | None = None) -> dict[str, Any]:
    return {
        "replies": list(replies),
        "buttons": [{"id": i, "label": l} for i, l in buttons],
        "intent": intent,
        "confidence": confidence,
        "action": dict(action) if action else None,
        "state": state,
    }


def _show(value: Any) -> str:
    if isinstance(value, bool):
        return "أيوه" if value else "لا"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


class ActionFlow:
    def __init__(self, registry: Registry, router: Router, executor: Executor | None = None,
                 drafts: DraftStore | None = None, clock: Callable[[], float] = time.time):
        self.registry = registry
        self.router = router
        self.executor = executor
        self.drafts = drafts or DraftStore()
        self.clock = clock

    @classmethod
    def from_env(cls, find_listing: Callable[[str], Sequence[str]] | None = None) -> "ActionFlow":
        from .router import ModelIntent
        registry = Registry.load()
        router = Router(registry, model=ModelIntent.from_env(), find_listing=find_listing)
        return cls(registry, router, Executor.from_env())

    # -- entry point -------------------------------------------------------
    def handle(self, account: Account, session_id: str, text: str,
               button: str | None = None) -> dict[str, Any] | None:
        key = (account.user_id, session_id)
        now = self.clock()
        pending = self.drafts.get(key, now)

        if pending is not None and pending.awaiting:
            return self._answer_question(account, session_id, key, pending, text, button)
        if pending is not None and pending.draft_text:
            if is_confirm(text, button):
                return self._execute(account, session_id, key, pending)
            if is_cancel(text, button):
                self.drafts.drop(key)
                return _reply(["تم إلغاء المسودة، ومفيش حاجة اتبعتت للسيرفر."], state="action_cancelled")
            self.drafts.drop(key)

        intent = self.router.route(text, account)
        if intent is None:
            if button and self.registry.get(button) is not None:
                try:
                    action = self.registry.authorize(button, account.roles)
                except ActionRefused as refused:
                    return _reply([refused.message_ar], state="action_refused", intent=button)
                return self._continue(account, session_id, key, action, {}, "button")
            return None
        return self._dispatch(account, session_id, key, intent)

    def _dispatch(self, account: Account, session_id: str, key: tuple[str, str],
                  intent: Intent) -> dict[str, Any] | None:
        if intent.candidates:
            return self._clarify(intent)
        if intent.action == "pause_listing":
            return _reply([PAUSE_ABSENT_AR], state="action_absent", intent="pause_listing")

        try:
            action = self.registry.authorize(intent.action, account.roles)
        except UnknownAction:
            return None
        except ActionRefused as refused:
            return _reply([refused.message_ar], state="action_refused", intent=intent.action)

        return self._continue(account, session_id, key, action, intent.params, intent.source,
                              intent.field_hint)

    # -- one step at a time ------------------------------------------------
    def _continue(self, account: Account, session_id: str, key: tuple[str, str], action: Action,
                  params: Mapping[str, Any], source: str,
                  field_hint: str | None = None) -> dict[str, Any]:
        collected = dict(params)
        if action.any_of and not any(p in collected for p in action.any_of):
            if field_hint:
                self.drafts.put(key, Pending(action=action.name, params=collected,
                                             awaiting=field_hint))
                return _reply([action.ask(field_hint)], state="action_collect", intent=action.name)
            self.drafts.put(key, Pending(action=action.name, params=collected, awaiting="*field*"))
            return _reply(["تحب تعدل إيه بالظبط؟ قولي الحقل والقيمة (مثال: السعر ٣٢٠٠٠)."],
                          state="action_collect", intent=action.name)
        missing = [p for p in action.required if p not in collected]
        if missing:
            self.drafts.put(key, Pending(action=action.name, params=collected, awaiting=missing[0]))
            return _reply([action.ask(missing[0])], state="action_collect", intent=action.name)

        if action.write:
            draft_text = self._render_draft(action, collected)
            self.drafts.put(key, Pending(action=action.name, params=collected, draft_text=draft_text))
            return _reply(
                [draft_text, "أأكد التنفيذ؟"],
                buttons=(("confirm", "أيوه، نفّذ"), ("cancel", "لا، بلاش")),
                state="action_confirm",
                action={"type": action.name, "method": action.method, "path": action.path,
                        "params": collected, "write": True, "source": source},
                intent=action.name,
            )

        return self._read(account, session_id, action, collected)

    def _answer_question(self, account: Account, session_id: str, key: tuple[str, str],
                         pending: Pending, text: str, button: str | None) -> dict[str, Any]:
        action = self.registry.get(pending.action)
        if action is None:
            self.drafts.drop(key)
            return None  # type: ignore[return-value]

        fresh = self.router.route(text, account)
        if fresh is not None and fresh.action and fresh.action != pending.action:
            # a new instruction is not the answer to the question we asked
            self.drafts.drop(key)
            return self._dispatch(account, session_id, key, fresh)
        if pending.awaiting == "*field*":
            found = self.router.extract(action, text)
            if not found:
                return _reply(["مش فاهم الحقل المطلوب. قولي الحقل والقيمة (مثال: السعر ٣٢٠٠٠)."],
                              state="action_collect", intent=action.name)
            merged = {**pending.params, **found}
            self.drafts.drop(key)
            return self._continue(account, session_id, key, action, merged, "collect")

        spec = action.params.get(pending.awaiting, {})
        value = coerce_value(spec, button if button not in (None, "confirm", "cancel") else text)
        if value is None:
            return _reply([f"معلومة مش واضحة. {action.ask(pending.awaiting)}"],
                          state="action_collect", intent=action.name)
        params = dict(pending.params)
        params[pending.awaiting] = value
        self.drafts.drop(key)
        return self._continue(account, session_id, key, action, params, "collect")

    def _clarify(self, intent: Intent) -> dict[str, Any]:
        buttons = []
        for name in intent.candidates:
            action = self.registry.get(name)
            if action is not None:
                buttons.append((name, action.summary_ar))
        return _reply(["تحب أعمل إيه بالظبط؟ اختار واحد."], buttons=tuple(buttons),
                      state="action_choose", intent=None)

    def _read(self, account: Account, session_id: str, action: Action,
              params: Mapping[str, Any]) -> dict[str, Any]:
        if self.executor is None:
            return _reply(["مفيش اتصال بالسيرفر متظبط."], state="action_done")
        result = self.executor.execute(action, params, account)
        return _reply([result.message_ar], state="action_done", intent=action.name,
                      action={"type": action.name, "result": result.to_dict()})

    def _execute(self, account: Account, session_id: str, key: tuple[str, str],
                 pending: Pending) -> dict[str, Any]:
        action = self.registry.get(pending.action)
        self.drafts.drop(key)
        if action is None:
            return _reply(["المسودة دي مش متاحة."], state="action_done")
        try:
            action = self.registry.authorize(action.name, account.roles)
        except ActionRefused as refused:
            return _reply([refused.message_ar], state="action_refused", intent=action.name)
        if self.executor is None:
            return _reply(["مفيش اتصال بالسيرفر متظبط، فمفيش حاجة اتبعتت."], state="action_done")
        result: Result = self.executor.execute(action, pending.params, account)
        return _reply([result.message_ar], state="action_done", intent=action.name,
                      action={"type": action.name, "params": pending.params,
                              "result": result.to_dict()})

    # -- the draft the account sees before anything is written --------------
    def _render_draft(self, action: Action, params: Mapping[str, Any]) -> str:
        lines = [f"هعمل الآتي: {action.effects_ar}."]
        for param, value in params.items():
            if param in action.path_params():
                lines.append(f"• {action.label(param)}: {_show(value)}")
                continue
            lines.append(f"• {action.label(param)}: {_show(value)}")
        lines.append(f"الطلب: {action.method} {action.path}")
        return "\n".join(lines)
