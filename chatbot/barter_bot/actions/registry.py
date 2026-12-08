"""The action registry: what the bot may do, for whom, against which real route.

Nothing here guesses an endpoint. Every entry in registry.json names a route that exists in the
backend repository at the branch recorded in its `generated_from` block, and
tests/fixtures/bikia_routes.json is the route table read from that code. The test suite checks the
registry against that table, so an invented route fails the build.

Role scoping is enforced here, in code, on every call: hiding an action from a prompt is not
authorisation. A buyer asking to create a listing gets a refusal, not a silent reroute.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

DEFAULT_REGISTRY = Path(__file__).resolve().parent / "registry.json"

ROLE_NAMES = ("BUYER", "SELLER", "ADMIN", "OWNER", "SUPPORT_TEAM", "SITE_ADMIN")
ROLE_AR = {
    "BUYER": "مشتري",
    "SELLER": "بائع",
    "ADMIN": "أدمن",
    "OWNER": "صاحب الحساب",
    "SUPPORT_TEAM": "فريق الدعم",
    "SITE_ADMIN": "أدمن المنصة",
}
METHODS = ("GET", "POST", "PATCH", "DELETE")
PARAM_TYPES = ("text", "number", "uuid", "email", "enum", "boolean")
BOT_BLOCKED = ("media_upload",)


class RegistryError(ValueError):
    """The registry file itself is wrong; refuse to run with it."""


class UnknownAction(LookupError):
    def __init__(self, name: str):
        super().__init__(f"unknown action {name!r}")
        self.name = name


class ActionRefused(PermissionError):
    """The signed-in account's roles do not include this action."""

    def __init__(self, action: "Action", roles: Sequence[str]):
        self.action = action
        self.roles = tuple(roles)
        allowed = "، ".join(ROLE_AR.get(r, r) for r in action.allowed_roles)
        mine = "، ".join(ROLE_AR.get(r, r) for r in roles) or "بدون دور"
        super().__init__(
            f"«{action.summary_ar}» مش متاح لدورك. الإجراء ده لـ {allowed}، ودورك الحالي {mine}."
        )
        self.message_ar = str(self)


def roles_ar(roles: Iterable[str]) -> str:
    return "، ".join(ROLE_AR.get(r, r) for r in roles) or "بدون دور"


@dataclass(frozen=True)
class Action:
    name: str
    summary_ar: str
    method: str
    path: str
    write: bool
    allowed_roles: tuple[str, ...]
    required: tuple[str, ...]
    optional: tuple[str, ...]
    any_of: tuple[str, ...]
    params: Mapping[str, Mapping[str, Any]]
    route_source: str
    route_guard: Any
    server_rules: tuple[str, ...]
    effects_ar: str
    bot_blocked: str | None = None
    resolve: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    # -- shape -------------------------------------------------------------
    def path_params(self) -> tuple[str, ...]:
        return tuple(re.findall(r"\{(\w+)\}", self.path))

    def body_params(self) -> tuple[str, ...]:
        skip = set(self.path_params())
        return tuple(p for p in (*self.required, *self.optional) if p not in skip)

    def param_names(self) -> tuple[str, ...]:
        return tuple(self.params)

    def label(self, param: str) -> str:
        return str(self.params.get(param, {}).get("ar") or param)

    def ask(self, param: str) -> str:
        spec = self.params.get(param, {})
        return str(spec.get("ask_ar") or f"قولي {self.label(param)}؟")

    # -- authorisation -----------------------------------------------------
    def accepts_role(self, roles: Iterable[str]) -> bool:
        return bool(set(roles) & set(self.allowed_roles))


@dataclass(frozen=True)
class Account:
    """The signed-in account a message came from. The token is passed per call and never stored."""

    user_id: str
    roles: tuple[str, ...]
    company_id: str | None = None
    token: str | None = field(default=None, repr=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Account":
        if not isinstance(data, Mapping):
            raise ValueError("account must be an object")
        user_id = data.get("user_id")
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("account.user_id must be a non-empty string")
        roles = data.get("roles")
        if not isinstance(roles, (list, tuple)) or not roles:
            raise ValueError("account.roles must be a non-empty list")
        cleaned: list[str] = []
        for role in roles:
            if not isinstance(role, str):
                raise ValueError("account.roles must be strings")
            name = role.strip().upper()
            if name not in ROLE_NAMES:
                raise ValueError(f"unknown role {role!r}")
            cleaned.append(name)
        company = data.get("company_id")
        if company is not None and not isinstance(company, str):
            raise ValueError("account.company_id must be a string")
        token = data.get("token")
        if token is not None and not isinstance(token, str):
            raise ValueError("account.token must be a string")
        return cls(user_id=user_id.strip(), roles=tuple(dict.fromkeys(cleaned)),
                   company_id=company or None, token=token or None)

    def key(self) -> str:
        return self.user_id


class Registry:
    def __init__(self, actions: Sequence[Action], meta: Mapping[str, Any] | None = None):
        self._actions = tuple(actions)
        self._by_name = {a.name: a for a in self._actions}
        if len(self._by_name) != len(self._actions):
            raise RegistryError("duplicate action name")
        self.meta = dict(meta or {})

    # -- loading -----------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path | None = None) -> "Registry":
        target = Path(path) if path else DEFAULT_REGISTRY
        with open(target, encoding="utf-8") as handle:
            data = json.load(handle)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Registry":
        if not isinstance(data, Mapping):
            raise RegistryError("registry must be an object")
        declared = tuple(data.get("roles") or ())
        if declared != ROLE_NAMES:
            raise RegistryError(f"registry roles {declared!r} do not match the backend RoleName enum")
        actions = []
        for raw in data.get("actions") or ():
            actions.append(_action_from(raw, declared))
        if not actions:
            raise RegistryError("registry has no actions")
        return cls(actions, data.get("generated_from"))

    # -- lookups -----------------------------------------------------------
    def actions(self) -> tuple[Action, ...]:
        return self._actions

    def get(self, name: str) -> Action | None:
        return self._by_name.get(name)

    def for_roles(self, roles: Iterable[str]) -> list[Action]:
        """Only the actions this account's roles may use: the registry's own scoping."""
        mine = set(roles)
        return [a for a in self._actions if a.accepts_role(mine)]

    def authorize(self, name: str, roles: Iterable[str]) -> Action:
        action = self.get(name)
        if action is None:
            raise UnknownAction(name)
        if not action.accepts_role(roles):
            raise ActionRefused(action, tuple(roles))
        return action

    def describe_for_prompt(self, roles: Iterable[str]) -> list[dict[str, Any]]:
        """Compact action list handed to the model: names, meaning and parameters only."""
        out = []
        for action in self.for_roles(roles):
            out.append({
                "name": action.name,
                "what": action.summary_ar,
                "required": list(action.required),
                "optional": list(action.optional),
                "writes": action.write,
            })
        return out


def _action_from(raw: Mapping[str, Any], roles: Sequence[str]) -> Action:
    if not isinstance(raw, Mapping):
        raise RegistryError("action must be an object")
    name = raw.get("name")
    if not isinstance(name, str) or not name:
        raise RegistryError("action name is required")
    method = raw.get("method")
    if method not in METHODS:
        raise RegistryError(f"{name}: method must be one of {METHODS}")
    path = raw.get("path")
    if not isinstance(path, str) or not path.startswith("/api/"):
        raise RegistryError(f"{name}: path must start with /api/")
    allowed = raw.get("allowed_roles")
    if not isinstance(allowed, list) or not allowed:
        raise RegistryError(f"{name}: allowed_roles is required")
    unknown = [r for r in allowed if r not in roles]
    if unknown:
        raise RegistryError(f"{name}: roles {unknown} are not backend roles")
    params = raw.get("params") or {}
    if not isinstance(params, Mapping):
        raise RegistryError(f"{name}: params must be an object")
    for param, spec in params.items():
        if not isinstance(spec, Mapping) or spec.get("type") not in PARAM_TYPES:
            raise RegistryError(f"{name}.{param}: type must be one of {PARAM_TYPES}")
    required = tuple(raw.get("required") or ())
    optional = tuple(raw.get("optional") or ())
    any_of = tuple(raw.get("any_of") or ())
    for group, label in ((required, "required"), (optional, "optional"), (any_of, "any_of")):
        missing = [p for p in group if p not in params]
        if missing:
            raise RegistryError(f"{name}: {label} names params with no spec: {missing}")
    blocked = raw.get("bot_blocked")
    if blocked is not None and blocked not in BOT_BLOCKED:
        raise RegistryError(f"{name}: bot_blocked must be one of {BOT_BLOCKED}")
    if not raw.get("route_source"):
        raise RegistryError(f"{name}: route_source is required")
    if not raw.get("summary_ar"):
        raise RegistryError(f"{name}: summary_ar is required")
    resolve = raw.get("resolve") or {}
    for param in resolve:
        if param not in params:
            raise RegistryError(f"{name}: resolve names an unknown param {param!r}")
    return Action(
        name=name,
        summary_ar=str(raw["summary_ar"]),
        method=method,
        path=path,
        write=bool(raw.get("write")),
        allowed_roles=tuple(allowed),
        required=required,
        optional=optional,
        any_of=any_of,
        params={k: dict(v) for k, v in params.items()},
        route_source=str(raw["route_source"]),
        route_guard=raw.get("route_guard"),
        server_rules=tuple(raw.get("server_rules") or ()),
        effects_ar=str(raw.get("effects_ar") or raw["summary_ar"]),
        bot_blocked=blocked,
        resolve={k: dict(v) for k, v in resolve.items()},
    )
