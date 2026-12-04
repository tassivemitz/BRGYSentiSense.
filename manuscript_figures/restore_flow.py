"""Restore the defended chapter, then add one green block at the end of Chapter 4."""

from __future__ import annotations

import shutil
from pathlib import Path

import pymupdf

from green_fill import CSS, FONT, PAGES, SHOT

ROOT = Path("/home/lawrenceatienza/Alfonso/Barangay Sentisense/BRGYSentiSense")
BASE = ROOT / "manuscript_figures" / "_before_restyle.pdf"
OUT = ROOT / "manuscript_figures" / "_flow.pdf"

# Added discussion, in reading order, placed after the dashboard section ends.
ORDER = [87, 94, 97, 100, 103, 107, 108, 112, 113, 114, 117, 118, 123]


def story_of(key):
    item = PAGES[key]
    if isinstance(item, tuple):
        return item[0], item[1]
    return "green", item


def make_page(doc, header, number, kind, story):
    page = doc.new_page(pno=-1, width=612, height=792)  # placeholder, moved later
    return page


def build_page(doc, at, header_doc, kind, story):
    page = doc.new_page(pno=at, width=612, height=792)
    page.show_pdf_page(
        pymupdf.Rect(0, 0, 612, 91),
        header_doc,
        0,
        clip=pymupdf.Rect(0, 0, 612, 91),
    )
    page.draw_rect(pymupdf.Rect(500, 58, 575, 88), color=(1, 1, 1), fill=(1, 1, 1), width=0)
    black = kind == "black"
    if not black:
        page.draw_rect(pymupdf.Rect(80, 100, 560, 748), color=(0.90, 0.97, 0.92), fill=(0.90, 0.97, 0.92), width=0)
    css = CSS if not black else CSS.replace("#0B6B32", "#000000")
    if kind == "image":
        box = pymupdf.Rect(108, 108, 540, 280)
        spare, scale = page.insert_htmlbox(box, story, css=css)
        bottom = box.y1 - spare
        rect = pymupdf.Rect(126, bottom + 8, 486, bottom + 220)
        page.insert_image(rect, filename=str(SHOT), keep_proportion=True)
        page.insert_htmlbox(
            pymupdf.Rect(108, rect.y1 + 2, 540, rect.y1 + 28),
            "<p class='cap'>Figure 7. Implemented resident portal.</p>",
            css=css,
        )
    else:
        spare, scale = page.insert_htmlbox(pymupdf.Rect(108, 108, 540, 742), story, css=css)
    if scale < 0.98:
        print("  scaled", scale)
    return page


def renumber(doc):
    start = None
    for i, page in enumerate(doc):
        nums = [w for w in page.get_text("words") if w[4] == "2" and w[1] < 90 and w[0] > 480]
        if nums:
            start = i - 1
            break
    if start is None:
        print("no page-number start")
        return
    print("page 1 at", start + 1)
    for i, page in enumerate(doc):
        if i < start:
            continue
        expected = str(1 + (i - start))
        nums = [w for w in page.get_text("words") if w[4].isdigit() and w[1] < 90 and w[0] > 480]
        if not nums:
            continue
        w = nums[-1]
        if w[4] == expected:
            continue
        page.add_redact_annot(pymupdf.Rect(w[0] - 1, w[1] - 1, w[2] + 2, w[3] + 1), fill=(1, 1, 1))
        page.apply_redactions(images=0)
        for annot in list(page.annots() or []):
            if annot.type[0] == 12:
                page.delete_annot(annot)
        x = w[0] if len(expected) <= len(w[4]) else w[2] - 6.4 * len(expected)
        page.insert_text((x, w[3] - 0.8), expected, fontfile=FONT, fontsize=12, color=(0, 0, 0))


def main():
    doc = pymupdf.open(BASE)
    header = pymupdf.open()
    header.insert_pdf(doc, from_page=89, to_page=89)
    doomed = [i for i, p in enumerate(doc) if "Added after the final defense" in (p.get_text() or "")]
    for i in reversed(doomed):
        doc.delete_page(i)
    print("removed", len(doomed), "inserted pages; now", doc.page_count)

    at = None
    for i, page in enumerate(doc):
        if "the-loop workflow for barangay governance" in (page.get_text() or ""):
            at = i + 1
            break
    if at is None:
        raise SystemExit("dashboard ending not found")
    print("green block starts at", at + 1)

    # Insert last story first so the block stays in ORDER.
    for key in reversed(ORDER):
        kind, story = story_of(key)
        build_page(doc, at, header, kind, story)
    print("inserted", len(ORDER), "pages; now", doc.page_count)
    renumber(doc)
    doc.save(OUT, garbage=1, deflate=True, use_objstms=0)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
