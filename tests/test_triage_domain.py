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

    # 2. A dark road is an unlit thoroughfare: Public Safety, not a repair ticket.
    streetlight = (
        "Pundido an bote kan streetlight sa tinampo, madulomon asin "
        "delikado sa banggi."
    )
    s = calibrate_triage(streetlight, SECTOR_INFRA, "Negative", "Urgent")
    check("unlit road is Safety", s["sector"], SECTOR_SAFETY)
    check("unlit road priority stays Urgent", s["priority"], "Urgent")

    # 3. A broken poste stays Infrastructure even when the same report mentions garbage.
    estero = (
        "Dae na naililimpyo an estero saamo. Puro basura na, nakakaabot na "
        "saamong harong an baho. Pundido man an poste!"
    )
    e = calibrate_triage(estero, SECTOR_HEALTH, "Negative", "Medium")
    check("broken poste stays Infrastructure", e["sector"], SECTOR_INFRA)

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
    check("drainage blockage is Health", dr["sector"], SECTOR_HEALTH)
    dr_wrong = calibrate_triage(drainage, "Others / General", "Neutral", "Low")
    check("drainage blockage from Others is Health", dr_wrong["sector"], SECTOR_HEALTH)

    # 14. A road that has gone dark is Public Safety, not an admin or repair label.
    zone_light = (
        "Mag-iirom na naman ang dalan sa Zone 5 dahil naputol ang poste kan streetlight "
        "at pirang linggo nang guba. Madipisil at peligroso para sa mga nag-uuli ki banggi."
    )
    scrubbed = anonymize_text(zone_light)["text"]
    check("zone_light.pii keeps poste", "poste" in scrubbed.lower(), True)
    check("zone_light.pii keeps streetlight", "streetlight" in scrubbed.lower(), True)
    zl = calibrate_triage(scrubbed, "Others / General", "Neutral", "Medium")
    check("zone_light.sector", zl["sector"], SECTOR_SAFETY)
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

    # An unlit road stays Safety even if the model picked another desk.
    check("unlit road from Health", calibrate_triage(zone_light, SECTOR_HEALTH, "Neutral", "Low")["sector"], SECTOR_SAFETY)
    check("unlit road from Infra", calibrate_triage(zone_light, SECTOR_INFRA, "Neutral", "Low")["sector"], SECTOR_SAFETY)
    check("unlit road from Peace", calibrate_triage(zone_light, SECTOR_PEACE, "Neutral", "Low")["sector"], SECTOR_SAFETY)

    # Others / General: civic docs stay admin; weeks of darkness are not Sunday hours.
    check("clearance stays Admin from Infra",
          calibrate_triage(civic, SECTOR_INFRA, "Neutral", "Low")["sector"],
          SECTOR_GENERAL)
    check("pirang linggo is not civic", is_administrative_inquiry(zone_light), False)
    check("office Sunday is civic", is_administrative_inquiry("Bukas po ba ang opisina sa linggo?"), True)
    check("praise stays Others", calibrate_triage(praise, SECTOR_GENERAL, "Positive", "Low")["sector"], SECTOR_GENERAL)

    # Guardrails must not steal a correct sector when the cue word is incidental.
    dirty_flood = (
        "Umapaw ang maruming baha mula sa baradong kanal papasok sa mga bahay "
        "sa Sitio Riverside, Dayangdang."
    )
    check(
        "dirty flood stays Health",
        calibrate_triage(dirty_flood, SECTOR_INFRA, "Neutral", "Low")["sector"],
        SECTOR_HEALTH,
    )
    clinic_outage = (
        "Walang kuryente ang barangay clinic kaya nasira ang mga bakuna at gamot sa Calauag."
    )
    check(
        "spoiled vaccines stay Health",
        calibrate_triage(clinic_outage, SECTOR_INFRA, "Neutral", "Low")["sector"],
        SECTOR_HEALTH,
    )
    pothole = (
        "Lumalalim na lubak at basag na semento sa kalsada ng Purok 1, Pacol, "
        "madalas may sumesemplang na nagmomotor."
    )
    check(
        "pothole stays Infrastructure",
        calibrate_triage(pothole, SECTOR_INFRA, "Negative", "High")["sector"],
        SECTOR_INFRA,
    )
    deep_pothole = (
        "Hararom na maray an lubak sa may tulay, haros matumba na an mga naka-motor "
        "pag nag-uuran ta dai nahihiling."
    )
    check(
        "deep pothole stays Infrastructure",
        calibrate_triage(deep_pothole, SECTOR_SAFETY, "Negative", "Urgent")["sector"],
        SECTOR_INFRA,
    )
    gas_leak = (
        "Nagliliyab na tangke ng LPG at may amoy ng tumatagas na gas "
        "sa residential compound sa Zone 4, Igualdad."
    )
    gas_fixed = calibrate_triage(gas_leak, SECTOR_HEALTH, "Neutral", "Low")
    check("LPG fire stays Safety", gas_fixed["sector"], SECTOR_SAFETY)
    check("LPG fire is Urgent", gas_fixed["priority"], "Urgent")
    cut_wire = (
        "Pinutol ng galit na kapitbahay ang kawad ng kuryente ng katabing bahay "
        "sa Zone 4, Liboton."
    )
    check(
        "neighbor cut wire stays Peace",
        calibrate_triage(cut_wire, SECTOR_INFRA, "Neutral", "Low")["sector"],
        SECTOR_PEACE,
    )
    brawl = (
        "Naka-inom asin nagrarambulan an mga soltero sa plaza, "
        "nagbabaratilyahan nin botelya asin nagkakagulo."
    )
    check(
        "brawl without a weapon stays Peace",
        calibrate_triage(brawl, SECTOR_SAFETY, "Negative", "Medium")["sector"],
        SECTOR_PEACE,
    )

    # Chapter 3: flooding, fallen trees, and dangling cables are Public Safety.
    flood = calibrate_triage(
        "Bumaha sa Zone 3, abot tuhod na an tubig sa kalsada, delikado na an mga aki.",
        SECTOR_INFRA,
        "Neutral",
        "Low",
    )
    check("plain flood is Safety", flood["sector"], SECTOR_SAFETY)
    check("plain flood is at least High", flood["priority"] in ("High", "Urgent"), True)
    fallen = calibrate_triage(
        "Natumba an dakulang puno sa may tinampo pagkatapos kan bagyo.",
        SECTOR_INFRA,
        "Neutral",
        "Low",
    )
    check("fallen tree is Safety", fallen["sector"], SECTOR_SAFETY)
    fallen_post = calibrate_triage(
        "may bumagsak na poste dito malapit sa tulay pwede paki-aksyonan?",
        SECTOR_SAFETY,
        "Negative",
        "High",
    )
    check("fallen poste is Safety", fallen_post["sector"], SECTOR_SAFETY)
    cable = calibrate_triage(
        "May nakalawit na kable sa poste sa harap kan tindahan, delikado sa mga tawo.",
        SECTOR_INFRA,
        "Neutral",
        "Low",
    )
    check("dangling cable is Safety", cable["sector"], SECTOR_SAFETY)

    # Manuscript desks that must stay on the named sector.
    check(
        "streetlight repair is Infrastructure",
        calibrate_triage(
            "Pakiayos ang sirang streetlight sa harap ng bahay sa Zone 2.",
            SECTOR_SAFETY, "Negative", "Medium",
        )["sector"],
        SECTOR_INFRA,
    )
    check(
        "bridge repair is Infrastructure",
        calibrate_triage(
            "Sira ang tulay papunta sa purok, kailangan ng repair bago lumuwag.",
            SECTOR_SAFETY, "Negative", "Medium",
        )["sector"],
        SECTOR_INFRA,
    )
    check(
        "water connection is Infrastructure",
        calibrate_triage(
            "Walang tubig na naman, sira ang koneksyon namin sa Primewater.",
            SECTOR_HEALTH, "Negative", "Medium",
        )["sector"],
        SECTOR_INFRA,
    )
    check(
        "drainage construction is Infrastructure",
        calibrate_triage(
            "Itatayo ang bagong drainage sa kalsada ng Purok 3, civil works na ito.",
            SECTOR_HEALTH, "Neutral", "Low",
        )["sector"],
        SECTOR_INFRA,
    )
    check(
        "canal desilting is Health",
        calibrate_triage(
            "Kailangan i-desilt ang kanal, stagnant na ang tubig at mabaho.",
            SECTOR_INFRA, "Neutral", "Low",
        )["sector"],
        SECTOR_HEALTH,
    )
    check(
        "health center service is Health",
        calibrate_triage(
            "Pupunta po ako sa health center para magpabakuna ang anak ko.",
            SECTOR_GENERAL, "Neutral", "Low",
        )["sector"],
        SECTOR_HEALTH,
    )
    check(
        "boundary dispute is Peace",
        calibrate_triage(
            "Umaabot na sa bakod namin ang lote ng kapitbahay, gusto ko ng patawag.",
            SECTOR_INFRA, "Negative", "Low",
        )["sector"],
        SECTOR_PEACE,
    )

    print()
    print("=" * 78)
    print("LIVE COMPLAINTS — sector must match the incident, not a nearby noun")
    print("=" * 78)

    live = [
        ("garbage bags Bikol", "Duwang semana na dai naaagi ang truck, nagkakalarat na an mga supot sa kanto tapos kinakalkal pa kan mga ayam.", SECTOR_HEALTH, "Negative"),
        ("market sacks", "Tambak na yung mga sako sa gilid ng palengke, nilalangaw na nang husto at nakakasulasok na pag dumaan ka.", SECTOR_HEALTH, "Negative"),
        ("rotting waste", "Uncovered piles of rotting food waste have been left outside the market stalls for days, attracting rats and flies.", SECTOR_HEALTH, "Negative"),
        ("pitch black lamps", "None of the lamps along the main feeder road have been working for a month, leaving the entire stretch pitch black at night.", SECTOR_SAFETY, "Negative"),
        ("waiting shed fight", "May mga tambay na nag-iirinumang sa may waiting shed tapos nag-aaraway na naman, nakakatakot mag-agi.", SECTOR_PEACE, "Negative"),
        ("store break-in", "Pinasok na naman yung tindahan ni Aling Nena kagabi, sira yung kandado at limas lahat ng paninda.", SECTOR_SAFETY, "Negative"),
        ("stone throwing", "Halos gabi-gabi na lang may nagbabatuhan sa looban, at nagsisigawan sa daan, pati mga nakaparadang motor nadadamay.", SECTOR_PEACE, "Negative"),
        ("intoxicated gates", "A group of intoxicated men has been shouting and banging on gates along 4th Street past midnight.", SECTOR_PEACE, "Negative"),
        ("stolen mirrors", "Two motorcycles parked outside the apartment complex had their side mirrors and batteries stolen early this morning.", SECTOR_SAFETY, "Negative"),
        ("weak wall", "Maluyahon na an pundasyon kan lumang pader sa likod kan eskwelahan, baka biglang matumba pag nagbagyo.", SECTOR_SAFETY, "Negative"),
        ("sparking transformer", "Nag-aaso na an transformer sa may kanto tapos may nagkikirislap na kuryente pag naghahangin nin makusog.", SECTOR_SAFETY, "Negative"),
        ("thanks", "Maraming salamat po sa mabilis na pag-release ng ayuda para sa mga senior citizen namin dito", SECTOR_GENERAL, "Positive"),
        ("rabies schedule", "Ask ko lang po kung kailan ang schedule ng libreng anti-rabies vaccination para sa mga alagang aso.", SECTOR_GENERAL, "Neutral"),
    ]
    for name, text, sector, sentiment in live:
        fixed = calibrate_triage(text, SECTOR_INFRA, "Positive", "Low")
        check(name + ".sector", fixed["sector"], sector)
        check(name + ".sentiment", fixed["sentiment"], sentiment)
        if name == "rabies schedule":
            check(name + ".priority", fixed["priority"], "Low")
        if name == "pitch black lamps":
            check(name + ".priority at least High", fixed["priority"] in ("High", "Urgent"), True)

    print()
    print("=" * 78)
    print("AFFIX AND LABEL EDGES")
    print("=" * 78)
    selling = calibrate_triage(
        "Nagtitinda siya ng magazine sa barangay tuwing hapon.",
        "Not a sector",
        "Neutral",
        "Low",
    )
    check("short stem does not fire inside nagtitinda", selling["sector"], SECTOR_GENERAL)
    health_alias = calibrate_triage("Walang ibang detalye.", "Health", "Neutral", "Low")
    check("Health alias becomes official sector", health_alias["sector"], SECTOR_HEALTH)
    bikol_dirt = calibrate_triage(
        "Mabataon na po si udo kang orig kaining kataid mi po.",
        "Peace & Order",
        "Positive",
        "Low",
    )
    check("pig waste overrides Peace", bikol_dirt["sector"], SECTOR_HEALTH)
    unlit = calibrate_triage(
        "Madulom an tinampo ta pundido an streetlight.",
        "Public Infrastructure",
        "Neutral",
        "Low",
    )
    check("unlit road overrides Infrastructure", unlit["sector"], SECTOR_SAFETY)
    clearance = calibrate_triage(
        "Ano po ang requirements para sa barangay clearance?",
        "Health & Sanitation",
        "Negative",
        "High",
    )
    check("clearance overrides Health", clearance["sector"], SECTOR_GENERAL)

    print()
    if failures:
        print(f"RESULT: {len(failures)} FAILURE(S): {failures}")
        return 1
    print("RESULT: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
