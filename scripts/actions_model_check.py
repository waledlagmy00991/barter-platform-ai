"""Live check of the model path: a real provider call, nothing sent to the backend.

Part A sends one message per fresh conversation, so what you see is routing behaviour alone.
Part B is one conversation that shows the write rule: a draft, then the same account confirming,
and only then exactly one request.

Run:
    LLM_API_KEY_FILE=<file with the key> python scripts/actions_model_check.py
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from chatbot.barter_bot.actions.executor import Executor            # noqa: E402
from chatbot.barter_bot.actions.flow import ActionFlow              # noqa: E402
from chatbot.barter_bot.actions.registry import Account, Registry   # noqa: E402
from chatbot.barter_bot.actions.router import ModelIntent, Router   # noqa: E402

LISTING = "4f2c9a10-1111-4222-8333-444455556666"

ROUTING = [
    f"خلي إعلان الحديد {LISTING} سعره 29500",
    f"عايز أشيل إعلان حديد التسليح {LISTING} من السوق",
    f"خلي إعلان النحاس {LISTING} أحسن وصفه",
    "اعمل إعلان حديد تسليح 12 مم",
    "بياناتي إيه",
    "اوقف الإعلان",
    "اعمل حاجة في الإعلان",
    "محتاج حديد تسليح 12 مم في القاهرة",
]

CONVERSATION = [
    f"غير سعر الإعلان {LISTING}",
    "٣٣٠٠٠",
    "أيوه",
]


class RecordingHttp:
    """Answers every call with a canned 200 and records it. Nothing leaves this machine."""

    def __init__(self):
        self.calls = []

    def __call__(self, method, url, body, headers):
        self.calls.append({"method": method, "url": url, "body": body})
        return 200, {"success": True, "data": {"id": "canned"}}


def main():
    registry = Registry.load()
    model = ModelIntent.from_env()
    print(f"transport: {'real provider' if model.transport else 'none (no key)'}")
    account = Account.from_dict({"user_id": "u-demo", "roles": ["SELLER"], "token": "demo-token"})
    http = RecordingHttp()
    flow = ActionFlow(registry, Router(registry, model=model),
                      Executor(base_url="http://api.test", http=http))

    print("\n-- part A: one message per fresh conversation --")
    for index, message in enumerate(ROUTING):
        raw = model.classify(message, registry.for_roles(account.roles))
        out = flow.handle(account, f"a{index}", message)
        print(json.dumps({
            "message": message,
            "model": raw,
            "state": out and out["state"],
            "replies": out and out["replies"],
            "buttons": out and [b["label"] for b in out["buttons"]],
            "http_so_far": len(http.calls),
        }, ensure_ascii=False))

    print("\n-- part B: one conversation, a price change --")
    for message in CONVERSATION:
        before = len(http.calls)
        out = flow.handle(account, "b1", message)
        print(json.dumps({
            "message": message,
            "state": out and out["state"],
            "replies": out and out["replies"],
            "new_http_calls": http.calls[before:],
        }, ensure_ascii=False))

    print(f"\nhttp calls total: {len(http.calls)}")


if __name__ == "__main__":
    main()
