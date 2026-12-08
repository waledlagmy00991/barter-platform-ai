"""Buyer flow contract tests: extraction before questioning, no re-asking, search when enough.

These are the acceptance cases from the plan's worked-examples table, made executable.
"""
import json
import pathlib

import pytest

from chatbot.barter_bot.composer import Composer
from chatbot.barter_bot.dialogue import Bot, Session
from chatbot.barter_bot.intent import IntentClassifier
from chatbot.barter_bot.listings_client import Listing, SearchResult
from chatbot.barter_bot.retrieval import PriceRetriever

ROOT = pathlib.Path(__file__).resolve().parent.parent


class FakeSearch:
    """Stands in for ListingsClient.search; records every action it was asked to run."""

    def __init__(self, results=None):
        self.calls = []
        self.results = results if results is not None else []

    def __call__(self, action):
        self.calls.append(action)
        if callable(self.results):
            return self.results(action)
        if isinstance(self.results, list):
            return self.results.pop(0) if self.results else SearchResult(status="empty")
        return self.results


def ok(*titles):
    return SearchResult(status="ok", listings=[
        Listing(id=str(i), title=t, price=18500.0, unit="طن", quantity_available=40.0,
                city="العاشر من رمضان", condition="scrap")
        for i, t in enumerate(titles or ("خردة حديد تسليح 12 مم",))
    ])


@pytest.fixture(scope="module")
def classifier():
    return IntentClassifier.load(ROOT / "chatbot" / "barter_bot" / "intent_model.json")


@pytest.fixture()
def bot(classifier):
    return Bot(PriceRetriever(ROOT / "chatbot" / "data" / "prices.csv"), classifier)


def say(bot, sess, text):
    return bot.handle(sess, text)


# ---------------------------------------------------------------- extraction first
def test_his_example_extracts_material_and_quantity_then_asks_only_the_form(bot):
    sess = Session()
    reply = say(bot, sess, "عايز ١٠٠ كيلو حديد")

    assert sess.slots["quantity"]["value"] == 100.0
    assert sess.slots["quantity"]["unit"] == "كجم"
    assert "الكمية" not in " ".join(reply.text)      # never asks for what it already has
    assert "تسليح" in " ".join(reply.text) or "خردة" in " ".join(reply.text)


def test_material_and_city_from_one_sentence_asks_quantity_only(bot):
    sess = Session()
    reply = say(bot, sess, "حديد ١٢ تسليح في المنصورة")

    assert sess.slots["city"] == "المنصوره"
    assert "تسليح" in sess.slots["material"]["text"]
    assert "كام" in " ".join(reply.text)
    assert "أنهي خامة" not in " ".join(reply.text)


def test_full_sentence_searches_immediately_and_asks_nothing(bot):
    search = FakeSearch(ok())
    bot.buyer.search = search
    sess = Session()
    reply = say(bot, sess, "محتاج 5 طن حديد خردة من العاشر من رمضان وميزانيتي 40 ألف جنيه")

    assert len(search.calls) == 1
    action = search.calls[0]
    assert action["material"].startswith("حديد")
    assert action["city"] == "العاشر من رمضان"
    assert action["condition"] == "scrap"
    assert action["max_price"] == 40000.0
    assert action["quantity"]["value"] == 5.0
    assert "لقيت" in " ".join(reply.text)
    assert reply.state == "search_buy"                # stays open so a correction re-searches


def test_word_number_is_understood(bot):
    sess = Session()
    say(bot, sess, "مية كيلو حديد")
    assert sess.slots["quantity"]["value"] == 100.0
    assert sess.slots["quantity"]["unit"] == "كجم"


def test_vague_family_asks_one_family_question(bot):
    sess = Session()
    reply = say(bot, sess, "عايز حديد")
    text = " ".join(reply.text)
    assert "تسليح" in text or "خرده" in text


def test_question_word_never_leaks_into_the_search_term(bot):
    sess = Session()
    say(bot, sess, "عندك صاج؟")
    assert sess.slots["material"]["text"] == "صاج"


# ---------------------------------------------------------------- no re-asking
def test_a_filled_slot_is_never_asked_again(bot):
    search = FakeSearch(ok())
    bot.buyer.search = search
    sess = Session()

    say(bot, sess, "عايز حديد")                       # asks the family
    say(bot, sess, "تسليح")                           # answers it
    reply = say(bot, sess, "5 طن")                    # answers quantity

    asked = sess.slots.get("_asked", [])
    assert asked.count("quantity") <= 1
    assert "الكمية" not in " ".join(reply.text) or "لقيت" in " ".join(reply.text)


def test_a_correction_replaces_the_old_value_silently(bot):
    search = FakeSearch(ok())
    bot.buyer.search = search
    sess = Session()
    say(bot, sess, "عايز 5 طن حديد تسليح")
    say(bot, sess, "خليها 10 طن")
    assert sess.slots["quantity"]["value"] == 10.0
    assert len(search.calls) == 2                     # the correction re-ran the search
    assert search.calls[-1]["quantity"]["value"] == 10.0


# ---------------------------------------------------------------- degradation
def test_nothing_matching_says_so_and_shows_the_closest(bot):
    def results(action):
        if action.get("city") or action.get("condition"):
            return SearchResult(status="empty")
        return ok("حديد تسليح متاح")

    bot.buyer.search = FakeSearch(results)
    sess = Session()
    reply = say(bot, sess, "محتاج 5 طن حديد خردة في أسوان")
    text = " ".join(reply.text)
    assert "مفيش" in text
    assert "حديد تسليح متاح" in text


def test_nothing_at_all_is_said_plainly(bot):
    bot.buyer.search = FakeSearch(SearchResult(status="empty"))
    sess = Session()
    reply = say(bot, sess, "محتاج 5 طن حديد خردة في أسوان")
    assert "مفيش حاجة متاحة" in " ".join(reply.text)


def test_unavailable_search_is_said_plainly(bot):
    bot.buyer.search = FakeSearch(SearchResult(status="unavailable", detail="503"))
    sess = Session()
    reply = say(bot, sess, "محتاج 5 طن حديد خردة في أسوان")
    assert "مش قادر" in " ".join(reply.text)


def test_without_a_search_client_the_action_still_comes_back(bot):
    sess = Session()
    reply = say(bot, sess, "محتاج 5 طن حديد خردة في أسوان")
    assert reply.action["type"] == "search_listings"
    assert reply.action["quantity"]["value"] == 5.0


# ---------------------------------------------------------------- composer wiring
def _composer(reply, used_ids):
    body = json.dumps({"reply": reply, "used_ids": used_ids}, ensure_ascii=False)
    return Composer(transport=lambda _p: body)


def test_a_grounded_model_reply_is_shown(bot):
    bot.buyer.search = FakeSearch(ok())
    bot.buyer.composer = _composer("فيه خردة حديد بـ18500 جنيه للطن في العاشر من رمضان (0).", ["0"])
    sess = Session()
    reply = say(bot, sess, "محتاج 5 طن حديد خردة في العاشر من رمضان")
    assert "18500" in " ".join(reply.text)
    assert "لقيت" not in " ".join(reply.text)


def test_a_fabricating_model_reply_is_dropped(bot):
    bot.buyer.search = FakeSearch(ok())
    bot.buyer.composer = _composer("الإعلان بـ999 جنيه (0).", ["0"])
    sess = Session()
    reply = say(bot, sess, "محتاج 5 طن حديد خردة في العاشر من رمضان")
    assert "999" not in " ".join(reply.text)
    assert "لقيت" in " ".join(reply.text)


def test_a_trailing_size_is_not_shown_back_to_the_buyer():
    from chatbot.barter_bot.buyer_flow import _display_material
    assert _display_material("حديد تسليح مم") == "حديد تسليح"
    assert _display_material("حديد تسليح") == "حديد تسليح"


def test_the_search_term_has_no_leftover_size():
    from chatbot.barter_bot.buyer_flow import _display_material
    assert _display_material("حديد تسليح مم") == "حديد تسليح"
    assert _display_material("حديد تسليح 12 مم") == "حديد تسليح"
    assert _display_material("نحاس أحمر") == "نحاس أحمر"
