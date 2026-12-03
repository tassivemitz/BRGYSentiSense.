"""RA 10173 scrubber checks. Run with python tests/test_pii_anonymizer.py."""

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from pii_anonymizer import anonymize_text, engine_status

failures: list[str] = []


def check(name: str, actual, expected) -> None:
    ok = actual == expected
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {actual!r} (expected {expected!r})")
    if not ok:
        failures.append(name)


def main() -> int:
    status = engine_status()
    check("status.engine set", status["engine"] in ("presidio", "regex_fallback"), True)
    check("status.label mentions Presidio", "Presidio" in status["label"], True)

    phone = anonymize_text("Tawagan po ako sa 0917 123 4567 o sa 0917-123-4567.")
    check("mobile spaced", "0917" not in phone["text"], True)
    check("mobile dashed", "4567" not in phone["text"], True)
    check("mobile token", phone["text"].count("<PHONE>") >= 1, True)

    plus = anonymize_text("Text me at +63 917 123 4567.")
    check("plus63 masked", "917" not in plus["text"], True)

    landline = anonymize_text("Landline (02) 8123-4567 o kaya 02 8123-4567.")
    check("landline paren masked", "8123" not in landline["text"], True)
    check("landline token", "<PHONE>" in landline["text"], True)

    mail = anonymize_text("Email juan.santos@example.com para sa sagot.")
    check("email masked", "@" not in mail["text"], True)
    check("email token", "<EMAIL>" in mail["text"], True)

    lower = anonymize_text("reklamo ko si juan dela cruz")
    check("lowercase name masked", "juan" not in lower["text"].lower(), True)
    check("lowercase marker kept", lower["text"].lower().startswith("reklamo ko si <person>"), True)

    proper = anonymize_text("Ako si Juan Santos.")
    check("proper name masked", "Santos" not in proper["text"], True)
    check("proper marker kept", "si <PERSON>" in proper["text"], True)

    purok = anonymize_text("Sa Purok 3 Barangay Triangulo may basura.")
    check("purok masked", "Purok 3" not in purok["text"], True)
    check("barangay name masked", "Triangulo" not in purok["text"], True)
    check("complaint word kept", "basura" in purok["text"], True)

    office = anonymize_text("Tawagan ang Brgy Tanod sa hall, hindi ang kapitan.")
    check("brgy tanod kept", "Brgy Tanod" in office["text"], True)
    check("hall kept", "hall" in office["text"], True)
    check("kapitan kept", "kapitan" in office["text"], True)
    check("office is not an address", "<ADDRESS>" not in office["text"], True)

    zone = anonymize_text(
        "Mag-iirom na naman ang dalan sa Zone 5 dahil naputol ang poste kan streetlight."
    )
    check("zone number masked", "Zone 5" not in zone["text"], True)
    check("poste kept", "poste" in zone["text"], True)
    check("streetlight kept", "streetlight" in zone["text"], True)

    ordinance = anonymize_text("Sanggunian Ordinance No. 2023-07 ang basehan.")
    check("ordinance number kept", "2023-07" in ordinance["text"], True)

    plain = anonymize_text("Puro basura na sa estero at mabaho.")
    check("no pii flag", plain["pii_found"], False)
    check("estero kept", "estero" in plain["text"], True)
    if not status["presidio_available"]:
        check("no presidio uses regex fallback", plain["engine"], "regex_fallback")

    print("failures:", failures or "none")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
