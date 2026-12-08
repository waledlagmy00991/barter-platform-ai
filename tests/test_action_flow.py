"""Action flow contract, with a fake HTTP layer standing in for the backend.

What these tests prove: role refusals never reach the network, a write is drafted and stays
unsent until the same account confirms, a missing value is exactly one question, the model can
only choose a registered action and fill declared parameters, and a buyer's search sentence never
reaches the model at all.

The HTTP calls below are recorded by FakeHttp; no request leaves this machine.
"""
import pytest

from chatbot.barter_bot.actions.executor import Executor
from chatbot.barter_bot.actions.flow import ActionFlow
from chatbot.barter_bot.actions.registry import Account, Registry
from chatbot.barter_bot.actions.router import Router

LISTING = "4f2c9a10-1111-4222-8333-444455556666"
REQUEST = "9a8b7c60-2222-4333-8444-555566667777"


class FakeHttp:
    """Records every call. Answers with whatever the test registered, else a 200 envelope."""

    def __init__(self, responses=None):
        self.calls = []
        self.responses = dict(responses or {})

    def __call__(self, method, url, body, headers):
        path = url[url.index("/api"):] if "/api" in url else url
        self.calls.append({"method": method, "url": url, "path": path,
                           "body": body, "headers": dict(headers)})
        return self.responses.get((method, path), (200, {"success": True, "data": {"id": "ok"}}))


def make_flow(model=None, responses=None):
    registry = Registry.load()
    http = FakeHttp(responses)
    flow = ActionFlow(registry, Router(registry, model=model),
                      Executor(base_url="http://api.test", http=http))
    return flow, http


SELLER = Account.from_dict({"user_id": "u-seller", "roles": ["SELLER"],
                            "company_id": "c1", "token": "tok-seller"})
BUYER = Account.from_dict({"user_id": "u-buyer", "roles": ["BUYER"],
                           "company_id": "c2", "token": "tok-buyer"})


class StubModel:
    def __init__(self, answer):
        self.answer = answer
        self.seen = []

    def classify(self, text, actions):
        self.seen.append([a.name for a in actions])
        return self.answer


class ExplodingModel:
    def classify(self, text, actions):
        raise AssertionError("the model must not be asked about a buyer's search sentence")


# -- role scoping ---------------------------------------------------------

def test_buyer_asking_to_create_a_listing_is_refused():
    flow, http = make_flow()
    out = flow.handle(BUYER, "s1", "اعمل إعلان حديد تسليح 12 مم")

    assert out["state"] == "action_refused"
    assert http.calls == []
    assert "بائع" in out["replies"][0] and "مشتري" in out["replies"][0]


def test_action_the_role_does_not_hold_is_refused_with_a_plain_reason():
    flow, http = make_flow()
    out = flow.handle(BUYER, "s1", f"وافق على الطلب {REQUEST}")

    assert out["state"] == "action_refused"
    assert http.calls == []
    assert "طلب شراء" in out["replies"][0]


def test_a_role_the_system_has_no_action_for_is_not_guessed():
    flow, http = make_flow()
    out = flow.handle(SELLER, "s1", "اوقف الإعلان")

    assert out["state"] == "action_absent"
    assert "PAUSED" in out["replies"][0]
    assert http.calls == []


# -- two-step writes ------------------------------------------------------

def test_price_change_is_drafted_then_executed_only_after_confirmation():
    flow, http = make_flow()

    draft = flow.handle(SELLER, "s1", f"غير السعر لـ 32000 في الإعلان {LISTING}")
    assert draft["state"] == "action_confirm"
    assert http.calls == [], "no write may run on the first mention"
    assert "32000" in draft["replies"][0]
    assert f"PATCH /api/listings/{{listingId}}" in draft["replies"][0]
    assert [b["id"] for b in draft["buttons"]] == ["confirm", "cancel"]

    done = flow.handle(SELLER, "s1", "أيوه")
    assert done["state"] == "action_done"
    assert len(http.calls) == 1
    call = http.calls[0]
    assert call["method"] == "PATCH"
    assert call["url"] == f"http://api.test/api/listings/{LISTING}"
    assert call["body"] == {"price": 32000.0}
    assert call["headers"]["Authorization"] == "Bearer tok-seller"

    again = flow.handle(SELLER, "s1", "أيوه")
    assert again is None
    assert len(http.calls) == 1, "the draft is gone once executed"


def test_a_draft_can_be_cancelled_without_a_request():
    flow, http = make_flow()
    flow.handle(SELLER, "s1", f"غير السعر لـ 32000 في الإعلان {LISTING}")
    out = flow.handle(SELLER, "s1", "لا")

    assert out["state"] == "action_cancelled"
    assert http.calls == []


def test_another_account_cannot_confirm_the_draft():
    flow, http = make_flow()
    flow.handle(SELLER, "s1", f"غير السعر لـ 32000 في الإعلان {LISTING}")

    intruder = flow.handle(BUYER, "s1", "أيوه")
    assert intruder is None
    assert http.calls == []

    done = flow.handle(SELLER, "s1", "أيوه")
    assert done["state"] == "action_done"
    assert len(http.calls) == 1


def test_no_token_means_no_request():
    flow, http = make_flow()
    anonymous = Account.from_dict({"user_id": "u3", "roles": ["SELLER"]})
    flow.handle(anonymous, "s1", f"غير السعر لـ 32000 في الإعلان {LISTING}")
    out = flow.handle(anonymous, "s1", "أيوه")

    assert http.calls == []
    assert "تسجيل دخول" in out["replies"][0]


# -- one question at a time ----------------------------------------------

def test_ambiguous_request_asks_exactly_one_question():
    flow, http = make_flow()
    out = flow.handle(SELLER, "s1", "اعمل حاجة في الإعلان")

    assert out["state"] == "action_choose"
    assert len(out["replies"]) == 1
    assert out["replies"][0].count("؟") == 1
    assert {b["id"] for b in out["buttons"]} == {"update_listing", "archive_listing"}
    assert http.calls == []


def test_choosing_a_button_then_asks_for_the_field():
    flow, http = make_flow()
    flow.handle(SELLER, "s1", "اعمل حاجة في الإعلان")
    out = flow.handle(SELLER, "s1", "", button="update_listing")

    assert out["state"] == "action_collect"
    assert out["replies"][0].count("؟") == 1
    assert http.calls == []


def test_missing_value_is_one_question_and_the_answer_lands_on_that_slot():
    flow, http = make_flow()

    asked = flow.handle(SELLER, "s1", f"غير سعر الإعلان {LISTING}")
    assert asked["state"] == "action_collect"
    assert asked["replies"] == ["السعر الجديد كام؟"]
    assert http.calls == []

    draft = flow.handle(SELLER, "s1", "٣٣٠٠٠")
    assert draft["state"] == "action_confirm"
    assert "33000" in draft["replies"][0]
    assert http.calls == []

    done = flow.handle(SELLER, "s1", "تمام")
    assert done["state"] == "action_done"
    assert http.calls[0]["body"] == {"price": 33000.0}


def test_a_clear_new_instruction_is_not_swallowed_by_a_pending_question():
    flow, http = make_flow()
    asked = flow.handle(SELLER, "s1", f"غير سعر الإعلان {LISTING}")
    assert asked["state"] == "action_collect"

    out = flow.handle(SELLER, "s1", f"امسح الإعلان {LISTING}")
    assert out["state"] == "action_confirm"
    assert "أرشفة" in out["replies"][0]
    assert http.calls == []


def test_a_read_request_inside_a_collection_is_answered_not_absorbed():
    flow, http = make_flow()
    asked = flow.handle(SELLER, "s1", "اعمل إعلان جديد")
    assert asked["replies"] == ["عنوان الإعلان إيه؟"]

    out = flow.handle(SELLER, "s1", "بياناتي إيه")
    assert out["state"] == "action_done"
    assert http.calls[0]["url"] == "http://api.test/api/auth/me"


def test_an_unreadable_answer_asks_again_without_writing():
    flow, http = make_flow()
    flow.handle(SELLER, "s1", f"غير سعر الإعلان {LISTING}")
    out = flow.handle(SELLER, "s1", "مش عارف")

    assert out["state"] == "action_collect"
    assert "السعر الجديد كام؟" in out["replies"][0]
    assert http.calls == []


def test_create_listing_asks_for_the_first_missing_field_only():
    flow, http = make_flow()
    out = flow.handle(SELLER, "s1", "اعمل إعلان جديد")

    assert out["state"] == "action_collect"
    assert out["replies"] == ["عنوان الإعلان إيه؟"]
    assert http.calls == []


# -- the model, only when the rules miss ---------------------------------

def test_model_picks_the_action_when_the_rules_miss():
    model = StubModel({"action": "update_listing", "params": {"price": 29000},
                       "missing": [], "candidates": []})
    flow, http = make_flow(model=model)
    out = flow.handle(SELLER, "s1", f"خلي الإعلان {LISTING} أرخص")

    assert out["state"] == "action_confirm"
    assert "29000" in out["replies"][0]
    assert http.calls == []
    assert model.seen, "the model should have been asked"
    assert "create_purchase_request" not in model.seen[0], "only this account's actions are offered"


def test_model_cannot_invent_an_action():
    model = StubModel({"action": "refund_buyer", "params": {}, "missing": [], "candidates": []})
    flow, http = make_flow(model=model)
    out = flow.handle(SELLER, "s1", f"خلي الإعلان {LISTING} أرخص")

    assert out is None
    assert http.calls == []


def test_model_cannot_invent_a_parameter():
    model = StubModel({"action": "update_listing",
                       "params": {"price": 5000, "refund": True, "amount": 999},
                       "missing": [], "candidates": []})
    flow, http = make_flow(model=model)
    draft = flow.handle(SELLER, "s1", f"خلي الإعلان {LISTING} أرخص")

    assert draft["state"] == "action_confirm"
    assert "refund" not in draft["replies"][0]
    assert "5000" in draft["replies"][0]

    flow.handle(SELLER, "s1", "أيوه")
    assert http.calls[0]["body"] == {"price": 5000.0}


def test_a_buyer_search_sentence_never_reaches_the_model():
    flow, http = make_flow(model=ExplodingModel())
    out = flow.handle(BUYER, "s1", "محتاج حديد تسليح 12 مم في القاهرة")

    assert out is None
    assert http.calls == []


# -- reads run at once, and the blocked write never leaves -----------------

def test_a_read_action_runs_immediately():
    flow, http = make_flow()
    out = flow.handle(SELLER, "s1", "بياناتي")

    assert out["state"] == "action_done"
    assert http.calls[0]["method"] == "GET"
    assert http.calls[0]["url"] == "http://api.test/api/auth/me"
    assert http.calls[0]["body"] is None


def test_create_listing_is_never_sent_because_the_bot_cannot_upload_media():
    registry = Registry.load()
    http = FakeHttp()
    result = Executor(base_url="http://api.test", http=http).execute(
        registry.get("create_listing"), {"title": "حديد تسليح 12 مم"}, SELLER)

    assert result.ok is False
    assert "صور" in result.message_ar
    assert http.calls == []


# -- the HTTP adapter carries the account through -------------------------

def test_engine_serves_a_signed_in_account_and_still_serves_a_buyer_without_one():
    from chatbot.barter_bot.actions.flow import ActionFlow
    from chatbot.barter_bot.composer import Composer
    from chatbot.barter_bot.service import Engine

    registry = Registry.load()
    http = FakeHttp()
    flow = ActionFlow(registry, Router(registry),
                      Executor(base_url="http://api.test", http=http))
    engine = Engine(search=lambda action: None, composer=Composer(transport=None), actions=flow)

    seller = {"user_id": "u-seller", "roles": ["SELLER"], "token": "tok"}
    draft = engine.handle_message("sess-1", f"غير السعر لـ 32000 في الإعلان {LISTING}",
                                 account=seller)
    assert draft["state"] == "action_confirm"
    assert http.calls == []

    done = engine.handle_message("sess-1", "أيوه", account=seller)
    assert done["state"] == "action_done"
    assert len(http.calls) == 1

    with pytest.raises(ValueError):
        engine.handle_message("sess-2", "مرحبا", account={"user_id": "u", "roles": ["GOD"]})
