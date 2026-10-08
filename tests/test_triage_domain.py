"""
Regression / unit tests for triage_domain guardrails.

Runs with plain ``python3 tests/test_triage_domain.py`` (no pytest required).
Every case guards an observed behaviour: the target Bikol sanitation
grievance must be corrected, and no existing routing must regress.
"""

import sys
from pathlib import Path

# Make the project importable when run from the repo root or the tests dir.
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from triage_domain import (  # noqa: E402
    SECTOR_HEALTH,
    SECTOR_INFRA,
    SECTOR_PEACE,
    SECTOR_SAFETY,
    build_signals,
    calibrate_sector,
    calibrate_sentiment,
    calibrate_priority,
    calibrate_triage,
)

TARGET = (
    "Mabataon na po si udo kang orig kaining kataid mi po, "
    "baka po pwede na po ining palinigan."
)

failures: list[str] = []


def check(name: str, actual, expected) -> None:
    ok = actual == expected
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}: {actual!r} (expected {expected!r})")
    if not ok:
        failures.append(name)


def main() -> int:
    print("=" * 78)
    print("TARGET CASE - Bikol sanitation grievance")
    print("=" * 78)

    signals = build_signals(TARGET)
    print("signals:", {
        k: v for k, v in signals.items()
        if v and k not in ("filth_terms",)
    })
    check("target.excrement detected", signals["excrement"], ["udo"])
    check("target.animal context (orig)", signals["has_animal_context"], True)
    check("target.cleaning request", signals["has_cleaning_request"], True)

    # Simulate the shipped model's wrong output feeding the guardrail.
    fixed = calibrate_triage(TARGET, SECTOR_SAFETY, "Positive", "Low")
    check("target.sector", fixed["sector"], SECTOR_HEALTH)
    check("target.sentiment", fixed["sentiment"], "Negative")
    check("target.priority", fixed["priority"], "High")
    check("target.sector reason set", fixed["reasons"]["sector"] is not None, True)

    print()
    print("=" * 78)
    print("REGRESSION CASES")
    print("=" * 78)

    # 1. Dengue / fogging already routes to Health - must stay Negative & >= High.
    dengue = (
        "Paki-schedule po nin fogging ta dakol na an lamok asin dengue "
        "sa samong purok."
    )
    d = calibrate_triage(dengue, SECTOR_HEALTH, "Negative", "Low")
    check("dengue.sector", d["sector"], SECTOR_HEALTH)
    check("dengue.sentiment", d["sentiment"], "Negative")
    check("dengue.priority raised", d["priority"] in ("High", "Urgent"), True)

    # 2. Streetlight / drainage complaints stay Public Infrastructure.
    streetlight = (
        "Pundido an bote kan streetlight sa tinampo, madulomon asin "
        "delikado sa banggi."
    )
    s = calibrate_triage(streetlight, SECTOR_INFRA, "Negative", "Urgent")
    check("streetlight.sector unchanged", s["sector"], SECTOR_INFRA)
    check("streetlight.priority unchanged", s["priority"], "Urgent")

    # 3. Clogged estero + garbage + broken poste keeps Infrastructure routing.
    estero = (
        "Dae na naililimpyo an estero saamo. Puro basura na, nakakaabot na "
        "saamong harong an baho. Pundido man an poste!"
    )
    e = calibrate_triage(estero, SECTOR_INFRA, "Negative", "Medium")
    check("estero.sector unchanged (has infra)", e["sector"], SECTOR_INFRA)

    # 4. KP Form 7 unpaid-debt dispute: sentiment flipped to Negative, sector kept.
    kp7 = (
        "Gusto ko magpatawag sa Lupon para sa KP Form 7 ta dai nagbabayad "
        "nin utang an sakong kataid."
    )
    k = calibrate_triage(kp7, SECTOR_PEACE, "Positive", "Low")
    check("kp7.sector unchanged", k["sector"], SECTOR_PEACE)
    check("kp7.sentiment corrected", k["sentiment"], "Negative")

    # 5. Civic praise stays Positive and Low.
    praise = "Kudos to the barangay council for the transparent financial report."
    p = calibrate_triage(praise, "Others / General", "Positive", "Low")
    check("praise.sentiment stays Positive", p["sentiment"], "Positive")
    check("praise.priority stays Low", p["priority"], "Low")

    # 6. Weapon / emergency hazard keeps Public Safety and forces Negative.
    weapon = (
        "May nakatambay na naghahamon nin away asin may dalang patalim "
        "sa may kanto."
    )
    w = calibrate_triage(weapon, SECTOR_SAFETY, "Negative", "Medium")
    check("weapon.sector unchanged", w["sector"], SECTOR_SAFETY)

    # 7. Pure English sanitation (sewage) is caught; medium (no bio vector).
    sewage = "There is overflowing sewage from the septic tank next door."
    x = calibrate_triage(sewage, "Others / General", "Neutral", "Low")
    check("sewage.sector", x["sector"], SECTOR_HEALTH)
    check("sewage.sentiment", x["sentiment"], "Negative")
    check("sewage.priority (biohazard -> High)", x["priority"], "High")

    # 8. Word boundary: 'nagdudugo' must NOT be read as excrement 'udo'.
    boundary = build_signals("Nagdudugo an sakong dungo pagkatapos kan away.")
    check("boundary.no false excrement", boundary["excrement"], [])

    print()
    if failures:
        print(f"RESULT: {len(failures)} FAILURE(S): {failures}")
        return 1
    print("RESULT: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
