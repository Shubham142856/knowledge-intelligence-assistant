"""One fictional campus. Store only the preferred topic, never the policy value."""
from datetime import date
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"research"))
sys.path.insert(0, str(ROOT/"ASTRA71"/"lab"))
from astra import Turn, Scope, review
from pdf_demo import fixture
from session import Store


def ask(store, manifest, question, select, remember=False):
    scope = Scope("demo", frozenset({"public"}))
    day = date(2026, 5, 1)
    user = "fictional-campus/student-1/session-1"
    turn = Turn(question, scope, day)
    if not turn.menu:
        return review("no_topic")
    hint = store.read(user, "topic")
    choice = select(turn.menu, hint if hint in turn.menu else None)
    answer = turn.confirm(choice, manifest, scope, day)
    if answer["decision"] == "answer" and remember is True:
        now = int(time.time())
        token = store.issue(user, "fixture-v1", "topic", choice, now)
        store.confirm(user, "fixture-v1", token, token, now, True)
    return answer


def select(menu, hint):
    print("Available topics", *menu)
    if hint:
        print("Previously confirmed in this session", hint)
    return input("Type one exact topic or press Enter for review: ").strip()


if __name__ == "__main__":
    if sys.platform == "win32" and ROOT.drive.upper() != "D:":
        raise SystemExit("Open the extracted project on D")
    with tempfile.TemporaryDirectory(dir=ROOT/"ASTRA71") as temp:
        manifest = fixture(temp)
        store = Store(Path(temp)/"demo.db")
        try:
            print("Fictional campus • 1 May 2026 • blank question exits")
            while question := input("Question: ").strip():
                allow = input("Remember topic for this demo session? [y/N] ") == "y"
                print(ask(store, manifest, question, select, allow))
        finally:
            store.close()
