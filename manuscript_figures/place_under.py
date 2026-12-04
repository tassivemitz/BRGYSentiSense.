"""Put each added explanation directly under its table or figure."""

from __future__ import annotations

from pathlib import Path

import pymupdf

ROOT = Path("/home/lawrenceatienza/Alfonso/Barangay Sentisense/BRGYSentiSense")
SRC = ROOT / "FOD-manuscript-WHOLE.pdf"
OUT = ROOT / "manuscript_figures" / "_under.pdf"
FONT = "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"
FIG = ROOT / "manuscript_figures"
WASH = (0.90, 0.97, 0.92)

CSS = """
body { font-family: "Liberation Serif", Times, serif; font-size: 11.5pt;
       color: #0B6B32; text-align: justify; line-height: 1.28; }
h1 { font-family: "Liberation Serif", Times, serif; font-size: 12pt;
     font-style: italic; font-weight: bold; color: #0B6B32;
     text-align: left; margin: 0 0 6pt 0; }
p { text-indent: 16pt; margin: 0 0 6pt 0; }
p.cap { text-indent: 0; text-align: center; font-weight: bold; font-style: italic; margin: 2pt 0 4pt 0; }
p.note { text-indent: 0; text-align: center; font-size: 10pt; font-style: italic; margin: 0 0 6pt 0; }
table { width: 100%; border-collapse: collapse; font-size: 9.5pt; margin: 2pt 0 8pt 0; }
th, td { border: 0.7pt solid #0B6B32; padding: 3pt 3pt; text-align: center; }
"""


def html(title, *paragraphs):
    parts = [f"<h1>{title}</h1>"] if title else []
    parts += [f"<p>{p}</p>" for p in paragraphs]
    return "".join(parts)


def wipe_below(page, y):
    page.add_redact_annot(pymupdf.Rect(0, y, 612, 792), fill=(1, 1, 1))
    page.apply_redactions(images=1)
    for annot in list(page.annots() or []):
        if annot.type[0] == 12:
            page.delete_annot(annot)


def stamp_header(page, header):
    page.show_pdf_page(pymupdf.Rect(0, 0, 612, 91), header, 0, clip=pymupdf.Rect(0, 0, 612, 91))
    page.draw_rect(pymupdf.Rect(500, 56, 580, 90), color=(1, 1, 1), fill=(1, 1, 1), width=0)
    page.insert_text((528, 78), "0", fontfile=FONT, fontsize=12, color=(0, 0, 0))


def place_clip(page, src, clip, y, max_h=300):
    h = clip.y1 - clip.y0
    if h > max_h:
        scale = max_h / h
        dw = 612 * scale
        x0 = (612 - dw) / 2
        page.show_pdf_page(pymupdf.Rect(x0, y, x0 + dw, y + max_h), src, 0, clip=clip)
        return y + max_h
    page.show_pdf_page(pymupdf.Rect(0, y, 612, y + h), src, 0, clip=clip)
    return y + h


def write_green(page, story, y0, y1):
    if y1 - y0 < 36:
        return 1.0
    page.draw_rect(pymupdf.Rect(78, y0, 562, y1), color=WASH, fill=WASH, width=0)
    spare, scale = page.insert_htmlbox(pymupdf.Rect(96, y0 + 4, 540, y1 - 2), story, css=CSS)
    print(f"    green {y0:.0f}-{y1:.0f} scale {scale:.2f} spare {spare:.0f}")
    return scale


def make_page(doc, at, header):
    page = doc.new_page(pno=at, width=612, height=792)
    stamp_header(page, header)
    return page


def explained(doc, at, header, src, table_clip, story, trail_clip=None, max_h=280):
    """One page: the table or figure, then the green explanation, then any short trailing lines."""
    page = make_page(doc, at, header)
    y = place_clip(page, src, table_clip, 96, max_h=max_h) + 8
    trail_h = 0 if trail_clip is None else (trail_clip.y1 - trail_clip.y0)
    same = trail_clip is not None and trail_h <= 170 and (740 - trail_h - 10) - y >= 70
    if same:
        write_green(page, story, y, 736 - trail_h)
        place_clip(page, src, trail_clip, 742 - trail_h, max_h=trail_h + 2)
        return 1
    write_green(page, story, y, 742)
    if trail_clip is None:
        return 1
    nxt = make_page(doc, at + 1, header)
    place_clip(nxt, src, trail_clip, 96, max_h=640)
    return 2


S6 = html(
    "Reading Table 6",
    "Table 6, printed above, is the balanced presentation of the complaint corpus. It is not the score of a classifier. Each of the five sectors is set at 23,500 records, and each sector is split 15 percent pure Bikol-Naga, 25 percent Filipino or Bikol-Tagalog, and 60 percent code-switched text. Those shares are equal because the corpus was built that way. They are not a count of how complaints arrive at a live barangay.",
    "Three counts in this chapter are three different cuts. The ingested file is 160,625 rows across 43,439 scenario families. Training uses 59,477 of those rows. Table 6 is the balanced 117,500-row table. Tables 7 and 9 and Figures 4, 5, and 6 use the least-similar held-out split of 5,430 complaints. On that split Public Infrastructure has 573 cases and Public Safety has 1,624. One reviewer in Pili, Camarines Sur checked linguistic and procedural plausibility. Cohen&rsquo;s kappa cannot be computed from one reviewer.",
)
S7 = html(
    "Reading Table 7",
    "Table 7, printed above, is the per-class score of the TF-IDF plus logistic regression edge model. It was fit on 59,477 rows and scored on 5,430 least-similar complaints. It was right on 5,031 of them: 92.65 percent accuracy and 0.9192 macro F1. These counts are the raw model. Dashboard overrides are not included.",
    "Health and Sanitation reaches F1 0.9868 (896 of 914 correct; the other 18 were called Public Safety). Public Safety reaches F1 0.9523 (1,527 of 1,624). Public Infrastructure is the smallest support, 573 cases, and 98 of them are wrong. Others / General is the catch-all: precision 0.8546 and recall 0.9243. Eighty-three Peace and Order cases and 71 Infrastructure cases are called Others, and 67 Others cases are called Peace and Order. Figure 4, on the next results page, shows the same counts as a matrix.",
)
S4 = html(
    "Reading Figure 4",
    "Figure 4, printed above, is the same sector test as Table 7. The dark diagonal is large because the synthetic complaints repeat sector words. The pale cells sit where one physical problem belongs to two offices. Sixty-five actual Safety cases are called Infrastructure, and six Infrastructure cases are called Safety, because a broken post or streetlight is both a civil-works defect and a hazard.",
    "This is a least-similar wording split, not an unseen-offense test. The offense titles still occur in training. The remaining 399 errors, 7.35 percent, are why Specific Objective 3 keeps an officer override. The withheld-title comparison is Table 10.",
)
S5 = html(
    "Reading Figure 5",
    "Figure 5, printed above, is the sentiment test. The model is correct on 5,426 of 5,430 complaints, 99.93 percent accuracy, macro F1 0.9662. The matrix is almost one dark cell because 5,364 complaints are Negative (98.78 percent), 22 are Neutral, and 44 are Positive. Negative has 5,363 correct and one called Positive. Neutral has 21 correct and one called Negative. Positive has 42 correct and two called Neutral.",
    "An answer of Negative on every row would already reach 0.9877 accuracy and only 0.3313 macro F1. The 99.93 percent result is a small step above that majority answer. Any later report should print 5,364 Negative, 22 Neutral, and 44 Positive beside the accuracy.",
)
S6f = html(
    "Reading Figure 6",
    "Figure 6, printed above, is the priority test. The model is correct on 5,247 of 5,430 complaints, 96.63 percent accuracy and 0.9581 macro F1. The correct cells are Urgent 2,105, High 2,262, Medium 817, and Low 63. The labels are produced by the rule that combines sentiment, sector risk, and severity words. The model is reproducing that rule, not a separate human judgment.",
    "The mistakes stay on the next tier. On this split, Urgent is never sent to Low, and High is never sent to Urgent. The 500-record pilot in Table 8 is the warning: only 2 of 11 Urgent cases were recovered there, and 9 were called Low. The 96.63 percent should be quoted with the statement that the label was rule-derived.",
)
S8 = html(
    "Reading Table 8",
    "Table 8, printed above, is a pilot on 500 records, 350 for training and 150 for test. It is not the Specific Objective 2 result. Logistic regression beats random forest on every task: sentiment accuracy 0.8533 and macro F1 0.7485, sector accuracy 0.6133 and macro F1 0.6165, priority accuracy 0.6400 and macro F1 0.5528.",
    "The operational failure is priority. Only 2 of 11 Urgent complaints were labeled Urgent. Nine were called Low. Specific Objective 2 is the 5,430-row comparison in Table 9 and the withheld-title comparison in Table 10. Table 8 explains why the study did not stop at the small classical pilot. The two numbers are not interchangeable.",
)
S9 = html(
    "Reading Table 9",
    "Table 9, printed above, is the Specific Objective 2 comparison on the same 5,430 least-similar sector complaints. XLM-RoBERTa reaches 92.69 percent accuracy and 0.9221 macro F1. mBERT reaches 92.56 percent and 0.9218. TF-IDF plus the linear classifier reaches 92.65 percent and 0.9192. The 0.0003 macro F1 gap is about 7 of 5,430 cases. No second random seed was run.",
    "The synthetic complaints carry strong sector words, so word counts pick them up about as well as a transformer. Training loss fell to about 0.004969 and 0.001468 while validation loss stayed near 0.694006 and 0.707686. Least-similar wording is not the same test as a withheld offense title. That comparison is Table 10, on the next page.",
)
S10 = (
    "<h1>Table 10. Sector scores when the offense title is withheld</h1>"
    "<p class='note'>N = 480. Twelve offense titles are absent from the fit. Supports: Health and Sanitation 40, Others / General 160, Peace and Order 120, Public Infrastructure 40, Public Safety 120.</p>"
    "<table><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th><th>Peace and Order F1</th><th>Health F1</th><th>Infrastructure F1</th></tr>"
    "<tr><td>TF-IDF + logistic regression</td><td>0.6979</td><td>0.7284</td><td>0.1159</td><td>1.000</td><td>1.000</td></tr>"
    "<tr><td>mBERT</td><td>0.7271</td><td>0.7072</td><td>0.5251</td><td>0.6441</td><td>0.8081</td></tr>"
    "<tr><td>XLM-RoBERTa</td><td>0.7042</td><td>0.6818</td><td>0.6137</td><td>0.6265</td><td>0.6111</td></tr>"
    "</table>"
    "<p>Peace and Order is the collapse for the linear model: F1 0.1159 and recall 0.0667 on 120 rows, because those withheld titles do not reuse the n-grams the model memorized. Health and Infrastructure show a TF-IDF F1 of 1.0, but each has only 40 rows, so a perfect score there is a small sample. Table 10 does not replace Table 9. Table 9 says the three models are close when the offense has been seen. Table 10 says the linear model can fail when the title is new. Neither table is a field accuracy.</p>"
)
LANG = html(
    "Recommended action in Tagalog, Bikol-Naga, and English",
    "After sector, sentiment, and priority are set, the case screen shows a recommended action beside the retrieved ordinance text. One closed-class Bikol-Naga word, such as igdi, kamo, or nin, selects Bikol-Naga even when the sentence also uses po or paki. Two or more Tagalog or Filipino markers select the Tagalog reply. Otherwise the reply is English. A code-switched complaint is answered in Tagalog unless a Bikol-Naga function word is present.",
    "When the complaint matches a known situation, the screen uses prepared steps in the chosen language. A fallen post is routed to the infrastructure section, because the words poste, streetlight, and kuryente select that pack before the ordinance search runs. The steps below are those prepared steps. They are not a scored field sample, and no reply-language match rate was stored.",
)
STEPS = html(
    "Prepared steps for one fallen post",
    "Tagalog. (1) Ipadala ang naka-duty na Tanod sa natumbang poste sa loob ng 15 minuto, at ilayo ang mga residente sa mga kawad. (2) Lagyan ng hazard cone at caution tape ang paligid ng poste at ang kalsadang katabi nito. (3) Ipasa ang natumbang poste sa Barangay Infrastructure Committee at sa CASURECO II para iangat at ayusin. (4) Itala sa blotter ang lugar, ang sira, at ang oras, tapos sabihin sa residente kapag malinis na ang daan.",
    "Bikol-Naga. (1) Ipadaara an naka-duty na Tanod sa natumbang poste sa laog nin 15 minutos, asin ilayo an mga residente sa mga kawad. (2) Lagyan nin hazard cone asin caution tape an palibot kan poste asin an kalsadang kataid kaini. (3) Ipasa an natumbang poste sa Barangay Infrastructure Committee asin sa CASURECO II tanganing iangat asin ayuson. (4) Itala sa blotter an lugar, an sira, asin an oras, tapos sabihon sa residente kun malinis na an dalan.",
    "English. (1) Send the on-duty Tanod to the fallen pole within 15 minutes and keep residents away from the wires. (2) Place hazard cones and caution tape around the fallen pole and the road beside it. (3) Endorse the fallen pole to the Barangay Infrastructure Committee and CASURECO II for lifting and repair. (4) Record the place, the damage, and the time in the barangay blotter, then tell the resident when the path is clear.",
)
LLAMA = html(
    "How a reply is produced when no prepared steps match",
    "If the complaint does not match a prepared situation, locally hosted Llama 3 drafts four numbered steps from the retrieved ordinance excerpt alone. English complaints keep that draft. Filipino and Tagalog complaints send the English draft through NLLB-200. Central Bikol is not in that checkpoint, so a Bikol-Naga reply is drafted by Llama 3 directly. If that draft does not contain Bikol-Naga words, it is not shown.",
    "One official in Pili, Camarines Sur reviewed whether retrieved provisions were contextually plausible. That review is not Cohen&rsquo;s kappa, and library RAGAS scores were not logged. No reply-language match rate is reported.",
)


def story_page(doc, at, header, story):
    page = make_page(doc, at, header)
    write_green(page, story, 100, 742)
    return page


def shot_page(doc, at, header, path, caption, note):
    page = make_page(doc, at, header)
    rect = pymupdf.Rect(78, 100, 534, 430)
    page.insert_image(rect, filename=str(path), keep_proportion=True)
    # measure the drawn image by the same rect; keep_proportion leaves a band, caption goes under a fixed line
    write_green(page, f"<p class='cap'>{caption}</p><p>{note}</p>", 438, 742)
    return page


def renumber(doc):
    start = None
    for i, page in enumerate(doc):
        nums = [w for w in page.get_text("words") if w[4] == "2" and w[1] < 90 and w[0] > 480]
        if nums:
            start = i - 1
            break
    print("page 1 at", None if start is None else start + 1)
    if start is None:
        return
    for i, page in enumerate(doc):
        if i < start:
            continue
        expected = str(1 + (i - start))
        nums = [w for w in page.get_text("words") if w[4].isdigit() and w[1] < 90 and w[0] > 470]
        if not nums:
            continue
        w = nums[-1]
        if w[4] == expected:
            continue
        page.add_redact_annot(pymupdf.Rect(w[0] - 2, w[1] - 1, w[2] + 8, w[3] + 1), fill=(1, 1, 1))
        page.apply_redactions(images=0)
        for annot in list(page.annots() or []):
            if annot.type[0] == 12:
                page.delete_annot(annot)
        page.insert_text((w[0] if len(expected) <= len(w[4]) else w[2] - 6.2 * len(expected), w[3] - 0.6),
                         expected, fontfile=FONT, fontsize=12, color=(0, 0, 0))


def main():
    doc = pymupdf.open(SRC)
    header = pymupdf.open()
    header.insert_pdf(doc, from_page=87, to_page=87)
    # Drop the detached green block at the end of Chapter 4.
    start = next(i for i, p in enumerate(doc) if "three corpus cuts" in (p.get_text() or ""))
    end = start + 1
    while end < doc.page_count:
        text = doc[end].get_text() or ""
        head = " ".join(text.split()[:12])
        if "Notes" in head or "CHAPTER 5" in text[:500]:
            break
        end += 1
    print("delete", start + 1, "through", end, "now", doc.page_count)
    print("kept page starts:", " ".join((doc[end].get_text() or "").split()[:8]))
    for i in range(end - 1, start - 1, -1):
        doc.delete_page(i)
    print("after delete", doc.page_count)

    jobs = [
        # index, cut_y, table clip, trail clip, story, max figure height, also table 10?
        (100, 188, (82, 188), (190, 748), S9, 120, True),
        (98, 648, (360, 640), (646, 730), S8, 250, False),
        (96, 208, (206, 540), (546, 730), S6f, 280, False),
        (94, 318, (316, 650), (656, 740), S5, 280, False),
        (92, 302, (300, 632), (636, 740), S4, 280, False),
        (89, 400, (398, 575), (578, 732), S7, 200, False),
        (86, 422, (418, 645), (646, 728), S6, 240, False),
    ]
    for index, cut, table, trail, story, max_h, with10 in sorted(jobs, reverse=True):
        src = pymupdf.open()
        src.insert_pdf(doc, from_page=index, to_page=index)
        wipe_below(doc[index], cut)
        tclip = pymupdf.Rect(0, table[0], 612, table[1])
        rclip = pymupdf.Rect(0, trail[0], 612, trail[1])
        n = explained(doc, index + 1, header, src, tclip, story, rclip, max_h=max_h)
        if with10:
            story_page(doc, index + 2, header, S10)
            print("table", index + 1, "plus Table 10, pages added", n + 1)
        else:
            print("table/figure on pdf", index + 1, "pages added", n)

    # Three-language steps sit with the RAG section, before the dashboard heading.
    for i, page in enumerate(doc):
        if i < 80:
            continue
        if "Flet-Based Administrative Dashboard" in (page.get_text() or ""):
            src = pymupdf.open()
            src.insert_pdf(doc, from_page=i, to_page=i)
            wipe_below(doc[i], 224)
            story_page(doc, i + 1, header, LANG)
            story_page(doc, i + 2, header, STEPS)
            story_page(doc, i + 3, header, LLAMA)
            rest = make_page(doc, i + 4, header)
            place_clip(rest, src, pymupdf.Rect(0, 220, 612, 760), 96, max_h=560)
            print("language block before pdf", i + 1)
            break

    # Resident screens after the dashboard section closes.
    for i, page in enumerate(doc):
        if i < 80:
            continue
        text = page.get_text() or ""
        if "barangay governance" in text and "traceable" in text:
            shot_page(doc, i + 1, header, FIG / "resident_portal.jpg",
                      "Figure 7. Implemented resident portal, dark theme.",
                      "This is the working resident screen for Specific Objective 3. A guest may write in Bikol-Naga, Filipino, English, or a mix. The five sector chips are a hint. Free text is also accepted. On submit, the case receives a Case ID and a private PIN.")
            shot_page(doc, i + 2, header, FIG / "shot_form.jpg",
                      "Figure 8. Complaint form and the five sector chips.",
                      "The same screen, enlarged at the form. The chips are Health and Sanitation, Public Safety, Public Infrastructure, Peace and Order, and Others / General. The resident can also type without choosing a chip.")
            shot_page(doc, i + 3, header, FIG / "shot_side.jpg",
                      "Figure 9. Case overview and private tracking.",
                      "The side of the same screen. Case ID, status, sector, sentiment, language, and confidence appear after a complaint is filed. The tracking PIN is shown once and is not a staff password. No administrative Case Review photograph is included in this copy.")
            print("screenshots after pdf", i + 1)
            break

    renumber(doc)
    doc.save(OUT, garbage=1, deflate=True, use_objstms=0)
    print("wrote", OUT, "pages", doc.page_count)


if __name__ == "__main__":
    main()
