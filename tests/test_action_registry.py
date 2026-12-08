"""The registry may only name routes the backend really mounts, and must scope them by role.

The route table in tests/fixtures/bikia_routes.json was read from the backend repository
(es1amnagm/BIKIA, branch main) through the connected GitHub account. Every action in
registry.json is checked against it here, so an invented endpoint fails the suite.
"""
import copy
import json
import pathlib

import pytest

from chatbot.barter_bot.actions.registry import (
    ROLE_NAMES, Account, ActionRefused, Registry, RegistryError, UnknownAction)

ROOT = pathlib.Path(__file__).resolve().parent
FIXTURE = ROOT / "fixtures" / "bikia_routes.json"
REGISTRY_FILE = ROOT.parent / "chatbot" / "barter_bot" / "actions" / "registry.json"


@pytest.fixture(scope="module")
def registry():
    return Registry.load(REGISTRY_FILE)


@pytest.fixture(scope="module")
def routes():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture()
def raw_registry():
    return json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))


def test_roles_are_the_backend_enum(registry):
    assert ROLE_NAMES == ("BUYER", "SELLER", "ADMIN", "OWNER", "SUPPORT_TEAM", "SITE_ADMIN")
    assert registry.meta["repo"] == "es1amnagm/BIKIA"
    assert registry.meta["branch"] == "main"
    assert registry.meta["read_at"] == "2026-12-08"


def test_every_action_names_a_route_that_is_mounted(registry, routes):
    mounted = {(r["method"], r["path"]) for r in routes["routes"] if r["mounted"]}
    for action in registry.actions():
        assert (action.method, action.path) in mounted, (
            f"{action.name} names {action.method} {action.path}, which the backend does not mount")


def test_route_guards_agree_with_registry_roles(registry, routes):
    by_key = {(r["method"], r["path"]): r for r in routes["routes"]}
    for action in registry.actions():
        guard = by_key[(action.method, action.path)]["guard"]
        if isinstance(guard, list):
            assert set(action.allowed_roles) <= set(guard), (
                f"{action.name} allows roles the route does not: "
                f"{set(action.allowed_roles) - set(guard)}")
        elif guard == "commented_out":
            assert action.route_guard == "commented_out", (
                f"{action.name} sits on an unguarded route and must say so")
        elif guard == "authenticated":
            assert set(action.allowed_roles) == set(ROLE_NAMES)
        else:
            assert action.route_guard == guard


def test_unmounted_router_stays_out_of_the_registry(registry, routes):
    unmounted = {r["path"] for r in routes["routes"] if not r["mounted"]}
    assert unmounted, "the fixture should record at least the unmounted auction router"
    assert not any(a.path in unmounted for a in registry.actions())


def test_buyer_cannot_authorise_a_listing_write(registry):
    with pytest.raises(ActionRefused) as err:
        registry.authorize("create_listing", ["BUYER"])
    assert "بائع" in err.value.message_ar
    assert "مشتري" in err.value.message_ar


def test_for_roles_returns_only_what_the_role_may_use(registry):
    buyer = {a.name for a in registry.for_roles(["BUYER"])}
    seller = {a.name for a in registry.for_roles(["SELLER"])}
    site_admin = {a.name for a in registry.for_roles(["SITE_ADMIN"])}

    assert "create_listing" not in buyer and "create_listing" in seller
    assert "approve_purchase_request" in seller and "approve_purchase_request" not in buyer
    assert "create_purchase_request" in buyer and "create_purchase_request" not in seller
    assert "create_category" in site_admin and "create_category" not in seller
    assert "whoami" in buyer and "whoami" in seller


def test_unknown_action_is_refused_not_guessed(registry):
    with pytest.raises(UnknownAction):
        registry.authorize("refund_buyer", ["OWNER"])


def test_pause_is_recorded_as_absent_rather_than_invented(registry):
    assert registry.get("pause_listing") is None
    assert any("PAUSED" in line for line in registry.meta["absent"])


def _broken(raw, mutate):
    data = copy.deepcopy(raw)
    mutate(data["actions"][0])
    return data


@pytest.mark.parametrize("mutate, message", [
    (lambda a: a.update(path="/listings"), "path"),
    (lambda a: a.update(method="PUT"), "method"),
    (lambda a: a.update(allowed_roles=["OWNER", "GOD"]), "roles"),
    (lambda a: a.update(required=["title"]), "required"),
    (lambda a: a.update(route_source=""), "route_source"),
    (lambda a: a.update(params={"x": {"type": "money"}}, required=[], optional=[]), "type"),
])
def test_a_bad_registry_entry_stops_the_bot(raw_registry, mutate, message):
    with pytest.raises(RegistryError) as err:
        Registry.from_dict(_broken(raw_registry, mutate))
    assert message in str(err.value)


def test_duplicate_names_are_refused(raw_registry):
    data = copy.deepcopy(raw_registry)
    data["actions"].append(copy.deepcopy(data["actions"][0]))
    with pytest.raises(RegistryError):
        Registry.from_dict(data)


def test_account_rejects_unknown_roles_and_empty_identity():
    with pytest.raises(ValueError):
        Account.from_dict({"user_id": "u1", "roles": ["GOD"]})
    with pytest.raises(ValueError):
        Account.from_dict({"user_id": "", "roles": ["BUYER"]})
    with pytest.raises(ValueError):
        Account.from_dict({"user_id": "u1", "roles": []})
    account = Account.from_dict({"user_id": "u1", "roles": ["buyer", "BUYER"],
                                 "token": "secret-token-abc"})
    assert account.roles == ("BUYER",)
    assert "secret-token-abc" not in repr(account), "the token must not show up in a repr"
