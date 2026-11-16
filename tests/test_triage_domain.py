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

from pii_anonymizer import anonymize_text  # noqa: E402
from triage_domain import (  # noqa: E402
    SECTOR_GENERAL,
    SECTOR_HEALTH,
    SECTOR_INFRA,
    SECTOR_PEACE,
    SECTOR_SAFETY,
    build_signals,
    calibrate_triage,
    is_administrative_inquiry,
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

    # 6b. Bikol fight + bolo must not fall through to Others / General.
    bikol_weapon = (
        "Igwang nag aalok samo ning suntokan, tapos si kaibahan igwang dara na sundang."
    )
    bw = calibrate_triage(bikol_weapon, "Others / General", "Negative", "Medium")
    check("bikol_weapon.sector", bw["sector"], SECTOR_SAFETY)
    check("bikol_weapon.priority", bw["priority"], "Urgent")

    # 6c. Neighbor word alone must not steal a pig-sanitation complaint.
    pig = calibrate_triage(TARGET, SECTOR_PEACE, "Negative", "Medium")
    check("pig_from_peace.sector", pig["sector"], SECTOR_HEALTH)

    # 7. Pure English sanitation (sewage) is caught; medium (no bio vector).
    sewage = "There is overflowing sewage from the septic tank next door."
    x = calibrate_triage(sewage, "Others / General", "Neutral", "Low")
    check("sewage.sector", x["sector"], SECTOR_HEALTH)
    check("sewage.sentiment", x["sentiment"], "Negative")
    check("sewage.priority (biohazard -> High)", x["priority"], "High")

    # 8. Word boundary: 'nagdudugo' must NOT be read as excrement 'udo'.
    boundary = build_signals("Nagdudugo an sakong dungo pagkatapos kan away.")
    check("boundary.no false excrement", boundary["excrement"], [])

    # 9. Screenshot regression: videoke/inuman ON the street is Peace, not Infrastructure.
    street_videoke = (
        "Kada banggi na sana may nag-iinuman at nagva-videoke sa kalsada kan Zone 4 "
        "lampas na sa curfew. Dai na makaturog ang mga tawo dahil sa karibokan ninda."
    )
    sv = calibrate_triage(street_videoke, SECTOR_INFRA, "Negative", "Low")
    check("street_videoke.sector", sv["sector"], SECTOR_PEACE)
    check("street_videoke.priority at least Medium", sv["priority"] in ("Medium", "High", "Urgent"), True)

    # 10. Screenshot regression: clearance/indigency inquiry is civic, not dengue.
    civic = (
        "Ano po an mga rekisitos para sa pagkuha nin Barangay Clearance "
        "asin Indigency Certificate?"
    )
    cv = calibrate_triage(civic, SECTOR_HEALTH, "Neutral", "Low")
    check("civic.sector", cv["sector"], "Others / General")
    check("civic.priority stays Low", cv["priority"], "Low")

    # 11. Reckless driving + missing tanod at a school is Public Safety, not a broken road.
    school_traffic = (
        "Labi na ang kaskas kan mga nagmomotor at tricycle dyan sa may eskwelahan pag hapon. "
        "Wara man ki barangay tanod na nag-aassist sa mga estudyante pag luwas ninda sa klase."
    )
    st = calibrate_triage(school_traffic, SECTOR_INFRA, "Neutral", "Low")
    check("school_traffic.sector", st["sector"], SECTOR_SAFETY)
    check("school_traffic.sentiment", st["sentiment"], "Negative")
    check("school_traffic.priority at least High", st["priority"] in ("High", "Urgent"), True)

    # 12. Obstructive parking that endangers walkers is Public Safety, not infrastructure repair.
    parking = (
        "Balingasagon ang mga nakaparadang sasakyan sa magkabilang gilid kan kalsada sa Zone 1. "
        "Sadiit na sana ang daanan at delikado na para sa mga naglalakad na residente."
    )
    pk = calibrate_triage(parking, SECTOR_INFRA, "Neutral", "Low")
    check("parking.sector", pk["sector"], SECTOR_SAFETY)
    check("parking.sentiment", pk["sentiment"], "Negative")
    check("parking.priority at least High", pk["priority"] in ("High", "Urgent"), True)

    # 13. Actual drainage blockage must remain Public Infrastructure.
    drainage = (
        "Sana man tabi ma-inspeksyon ang drainage sa likod kan palengke ta sobrang bara "
        "na kan maitim at mabahong tubig."
    )
    dr = calibrate_triage(drainage, SECTOR_INFRA, "Negative", "High")
    check("drainage.sector unchanged", dr["sector"], SECTOR_INFRA)
    dr_wrong = calibrate_triage(drainage, "Others / General", "Neutral", "Low")
    check("drainage.sector forced from Others", dr_wrong["sector"], SECTOR_INFRA)

    # 14. Screenshot: Zone 5 streetlight must not fall to Admin / Others / Neutral.
    zone_light = (
        "Mag-iirom na naman ang dalan sa Zone 5 dahil naputol ang poste kan streetlight "
        "at pirang linggo nang guba. Madipisil at peligroso para sa mga nag-uuli ki banggi."
    )
    scrubbed = anonymize_text(zone_light)["text"]
    check("zone_light.pii keeps poste", "poste" in scrubbed.lower(), True)
    check("zone_light.pii keeps streetlight", "streetlight" in scrubbed.lower(), True)
    zl = calibrate_triage(scrubbed, "Others / General", "Neutral", "Medium")
    check("zone_light.sector", zl["sector"], SECTOR_INFRA)
    check("zone_light.sentiment", zl["sentiment"], "Negative")
    check("zone_light.priority at least High", zl["priority"] in ("High", "Urgent"), True)

    print()
    print("=" * 78)
    print("FIVE-SECTOR LADDER — overlaps must not steal the wrong desk")
    print("=" * 78)

    # Health must keep pig waste even if the dump site is a kanal.
    pig_kanal = (
        "Nagpapalayas ng dumi ng baboy sa bukas na kanal ang kapitbahay, "
        "mabaho na po at baka magka-sakit."
    )
    pk_h = calibrate_triage(pig_kanal, SECTOR_INFRA, "Neutral", "Low")
    check("pig_kanal.sector Health not Infra", pk_h["sector"], SECTOR_HEALTH)

    dengue = calibrate_triage(
        "Paki-schedule po nin fogging ta dakol na an lamok asin dengue sa samong purok.",
        SECTOR_INFRA,
        "Neutral",
        "Low",
    )
    check("dengue not stolen by Infra", dengue["sector"], SECTOR_HEALTH)

    # Safety: live wire on a poste is still Public Safety, not streetlight repair.
    live = calibrate_triage(
        "May live wire na sumasayaw sa poste sa harap ng tindahan, napakadelikado.",
        SECTOR_INFRA,
        "Neutral",
        "Low",
    )
    check("live_wire.sector Safety", live["sector"], SECTOR_SAFETY)

    # Peace: videoke stays Peace even if the model or kalsada suggests Infra.
    check("videoke stays Peace from Health model",
          calibrate_triage(street_videoke, SECTOR_HEALTH, "Neutral", "Low")["sector"],
          SECTOR_PEACE)

    # Infra still wins when the model dumps streetlight into Health or Safety.
    check("streetlight from Health", calibrate_triage(zone_light, SECTOR_HEALTH, "Neutral", "Low")["sector"], SECTOR_INFRA)
    check("streetlight from Safety", calibrate_triage(zone_light, SECTOR_SAFETY, "Neutral", "Low")["sector"], SECTOR_INFRA)
    check("streetlight from Peace", calibrate_triage(zone_light, SECTOR_PEACE, "Neutral", "Low")["sector"], SECTOR_INFRA)

    # Others / General: civic docs stay admin; weeks of darkness are not Sunday hours.
    check("clearance stays Admin from Infra",
          calibrate_triage(civic, SECTOR_INFRA, "Neutral", "Low")["sector"],
          SECTOR_GENERAL)
    check("pirang linggo is not civic", is_administrative_inquiry(zone_light), False)
    check("office Sunday is civic", is_administrative_inquiry("Bukas po ba ang opisina sa linggo?"), True)
    check("praise stays Others", calibrate_triage(praise, SECTOR_GENERAL, "Positive", "Low")["sector"], SECTOR_GENERAL)

    print()
    if failures:
        print(f"RESULT: {len(failures)} FAILURE(S): {failures}")
        return 1
    print("RESULT: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
