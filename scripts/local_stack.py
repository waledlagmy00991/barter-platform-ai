"""One command: the AI search service and the bot, both on this machine, no Docker.

    python scripts/local_stack.py --backend http://localhost:5000
    python scripts/local_stack.py --check        # starts both, runs one message, exits

Only the backend base URL changes when their API is deployed: point --backend at it.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _get(url: str, timeout: float = 2.0):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "local-stack"}),
                                timeout=timeout) as response:
        return response.status, response.read()


def _post(url: str, payload: dict, timeout: float = 30.0):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": "application/json", "User-Agent": "local-stack"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, response.read()


def wait_for(url: str, seconds: float = 20.0) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            status, _ = _get(url)
            if status == 200:
                return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.2)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="run the bot and the AI service locally")
    parser.add_argument("--backend", default=os.environ.get("BIKIA_API_URL",
                                                            "http://localhost:5000"),
                        help="their listing API (default http://localhost:5000)")
    parser.add_argument("--ai-port", type=int, default=8100)
    parser.add_argument("--bot-port", type=int, default=8200)
    parser.add_argument("--no-ai", action="store_true",
                        help="run the bot only; it falls back to their text search")
    parser.add_argument("--check", action="store_true",
                        help="start both, send one buyer message, print the answer, exit")
    args = parser.parse_args()

    env = dict(os.environ)
    parts = [str(ROOT), str(ROOT / "chatbot")]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["BIKIA_API_URL"] = args.backend
    env["BARTER_BOT_PORT"] = str(args.bot_port)
    if args.no_ai:
        env.pop("AI_SEARCH_URL", None)
    else:
        env["AI_SEARCH_URL"] = f"http://127.0.0.1:{args.ai_port}"

    children: list[subprocess.Popen] = []
    try:
        if not args.no_ai:
            children.append(subprocess.Popen(
                [sys.executable, "-m", "semantic.local_server", "--port", str(args.ai_port)],
                cwd=str(ROOT), env=env))
        children.append(subprocess.Popen([sys.executable, "-m", "chatbot.run_service"],
                                         cwd=str(ROOT), env=env))

        ai_ok = args.no_ai or wait_for(f"http://127.0.0.1:{args.ai_port}/health")
        bot_ok = wait_for(f"http://127.0.0.1:{args.bot_port}/health")
        try:
            backend_ok = _get(args.backend.rstrip("/") + "/api/listings")[0] == 200
        except (urllib.error.URLError, OSError):
            backend_ok = False

        print("=" * 68)
        print(f"their listing API : {args.backend}  {'reachable' if backend_ok else 'NOT reachable'}")
        print(f"AI search service : {'off (--no-ai)' if args.no_ai else f'http://127.0.0.1:{args.ai_port}'}"
              f"  {'ok' if ai_ok else 'FAILED'}")
        print(f"barter bot        : http://127.0.0.1:{args.bot_port}  {'ok' if bot_ok else 'FAILED'}")
        if not backend_ok:
            print("their API is not answering: the bot falls back to its own text search")
        print("=" * 68)
        print(f'curl -s -X POST http://127.0.0.1:{args.bot_port}/message '
              f'-H "Content-Type: application/json" '
              f'-d \'{{"session_id":"1","text":"عايز 5 طن حديد تسليح 12 مم"}}\'')
        print("=" * 68, flush=True)

        if not bot_ok or (not args.no_ai and not ai_ok):
            print("one of the services did not start; stopping")
            return 1

        if args.check:
            status, raw = _post(f"http://127.0.0.1:{args.bot_port}/message",
                                {"session_id": "check", "text": "عايز 5 طن حديد تسليح 12 مم"})
            answer = json.loads(raw.decode("utf-8"))
            print(f"POST /message -> {status}")
            for line in answer.get("replies", []):
                print(f"  bot: {line}")
            return 0

        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nstopping")
        return 0
    finally:
        for child in children:
            child.send_signal(signal.SIGTERM)
        for child in children:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()


if __name__ == "__main__":
    raise SystemExit(main())
