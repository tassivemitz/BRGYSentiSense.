"""Guard civic/admin detection against duration 'linggo' (weeks)."""

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from triage_domain import is_administrative_inquiry  # noqa: E402

failures: list[str] = []


def check(name: str, actual, expected) -> None:
    ok = actual == expected
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {actual!r} (expected {expected!r})")
    if not ok:
        failures.append(name)


def main() -> int:
    street = (
        "mag-iirom na naman ang dalan sa zone 5 dahil naputol ang poste kan "
        "streetlight at pirang linggo nang guba."
    )
    check("weeks is not office hours", is_administrative_inquiry(street), False)
    check("clearance still civic", is_administrative_inquiry(
        "ano po an mga rekisitos para sa clearance"
    ), True)
    check("sunday hours still civic", is_administrative_inquiry(
        "bukas po ba ang opisina sa linggo?"
    ), True)
    if failures:
        print(f"RESULT: {len(failures)} FAILURE(S): {failures}")
        return 1
    print("RESULT: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
