"""Phase 5C. Single-process, single-user confirmation over trusted local fixtures."""
import argparse
import json
from datetime import date
from pathlib import Path

from pypdf.errors import PyPdfError
from pdf_search import Scope, verified
from router import choices

TOPICS = dict(tuition="tuition", application_fee="application", apply_by="deadline",
              pay_by="payment", housing="housing", refund="refund",
              eligibility="eligibility", documents="documents")


def review(reason):
    return dict(decision="review", reason=reason, answer="", citations=[])


class Turn:
    """A new question requires a new turn. Never deserialize this from a client."""

    def __init__(self, question, scope, day):
        self._context = (scope, day)
        self.menu = tuple(k for k in choices(question) if k in TOPICS)
        self._used = False

    def confirm(self, topic, manifest, scope, day):
        if self._used:
            return review("spent")
        self._used = True
        if self._context != (scope, day) or topic not in self.menu:
            return review("invalid_confirmation")
        key = TOPICS[topic]
        try:
            passages, deferred = verified(manifest, scope, day)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, PyPdfError):
            return review("verification_failed")
        current = [p for p in passages if p.key == key]
        if key in deferred or not current:
            return review(deferred.get(key, "no_evidence"))
        if len({p.text for p in current}) != 1:
            return review("conflict")
        return dict(decision="answer", topic=topic, as_of=day.isoformat(),
                    answer=current[0].text,
                    citations=[dict(file=p.source, page=p.page, sha256=p.digest)
                               for p in current])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("question")
    args = parser.parse_args()
    scope = Scope("demo", frozenset({"public"}))
    day = date(2026, 5, 1)
    turn = Turn(args.question, scope, day)
    print("Fictional campus |", day, "| choices:", *turn.menu)
    if turn.menu:
        try:
            topic = input("Type one exact topic or press Enter to decline: ").strip()
        except EOFError:
            topic = ""
        result = turn.confirm(topic, args.manifest, scope, day)
    else:
        result = review("no_topic")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
