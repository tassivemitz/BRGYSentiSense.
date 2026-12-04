"""Final manuscript: original chapter stays full; added pages are full too."""

from __future__ import annotations

from pathlib import Path

import pymupdf

ROOT = Path("/home/lawrenceatienza/Alfonso/Barangay Sentisense/BRGYSentiSense")
SRC = ROOT / "manuscript_figures" / "_flow.pdf"
OUT = ROOT / "manuscript_figures" / "_final.pdf"
FONT = "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"
FIG = ROOT / "manuscript_figures"

CSS = """
body { font-family: "Liberation Serif", Times, serif; font-size: 12pt;
       color: #0B6B32; text-align: justify; line-height: 1.32; }
h1 { font-family: "Liberation Serif", Times, serif; font-size: 12pt;
     font-style: italic; font-weight: bold; color: #0B6B32;
     text-align: left; margin: 0 0 6pt 0; }
p { text-indent: 18pt; margin: 0 0 7pt 0; }
p.cap { text-indent: 0; text-align: center; font-weight: bold; font-style: italic;
        font-size: 11pt; margin: 2pt 0 6pt 0; }
p.note { text-indent: 0; text-align: center; font-size: 10pt; font-style: italic; margin: 0 0 6pt 0; }
table { width: 100%; border-collapse: collapse; font-size: 9.5pt; margin: 0 0 8pt 0; }
th, td { border: 0.7pt solid #0B6B32; padding: 3pt; text-align: center; }
"""


def P(*paragraphs, title="", cap=""):
    parts = []
    if title:
        parts.append(f"<h1>{title}</h1>")
    if cap:
        parts.append(f"<p class='cap'>{cap}</p>")
    parts += [f"<p>{p}</p>" for p in paragraphs]
    return "".join(parts)


def stamp(page, header):
    page.show_pdf_page(pymupdf.Rect(0, 0, 612, 91), header, 0, clip=pymupdf.Rect(0, 0, 612, 91))
    page.draw_rect(pymupdf.Rect(498, 56, 582, 90), color=(1, 1, 1), fill=(1, 1, 1), width=0)
    page.insert_text((528, 78), "0", fontfile=FONT, fontsize=12, color=(0, 0, 0))


def new_page(doc, at, header):
    page = doc.new_page(pno=at, width=612, height=792)
    stamp(page, header)
    return page


def place_clip(page, src, clip, y, max_h):
    h = clip.y1 - clip.y0
    if h > max_h:
        scale = max_h / h
        dw = 612 * scale
        x0 = (612 - dw) / 2
        page.show_pdf_page(pymupdf.Rect(x0, y, x0 + dw, y + max_h), src, 0, clip=clip)
        return y + max_h
    page.show_pdf_page(pymupdf.Rect(0, y, 612, y + h), src, 0, clip=clip)
    return y + h


def write(page, story, y0, y1=736):
    spare, scale = page.insert_htmlbox(pymupdf.Rect(108, y0, 540, y1), story, css=CSS)
    print(f"    text {y0:.0f}-{y1:.0f} scale {scale:.2f} spare {spare:.0f} bottom {y1 - spare:.0f}")
    return spare, scale


def clip_of(doc, index):
    side = pymupdf.open()
    side.insert_pdf(doc, from_page=index, to_page=index)
    return side


def renumber(doc):
    start = None
    for i, page in enumerate(doc):
        if any(w[4] == "2" and w[1] < 90 and w[0] > 480 for w in page.get_text("words")):
            start = i - 1
            break
    print("arabic 1 at pdf", None if start is None else start + 1)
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
        page.add_redact_annot(pymupdf.Rect(w[0] - 2, w[1] - 1, w[2] + 10, w[3] + 1), fill=(1, 1, 1))
        page.apply_redactions(images=0)
        for annot in list(page.annots() or []):
            if annot.type[0] == 12:
                page.delete_annot(annot)
        x = w[0] if len(expected) <= len(w[4]) else w[2] - 6.2 * len(expected)
        page.insert_text((x, w[3] - 0.6), expected, fontfile=FONT, fontsize=12, color=(0, 0, 0))


# --- prose: long enough to finish the page under each exhibit ---

DASH = P(
    "The screens that belong with this result are the next three figures. Chapter 3 keeps the initial design. What the resident uses now is the dark portal: guest entry, five sector chips, and free text in Bikol-Naga, Filipino, English, or a mix. A filed complaint returns a Case ID and a private tracking PIN. The side panel then shows the predicted sector, the sentiment, the language, and the confidence. Marked names, phone numbers, and addresses are scrubbed before the complaint is stored. A bare name with no marker is not claimed to be removed.",
    "On the official side the case review keeps the model’s label and the officer’s label together, and an override is stored only with a reason. The cards that report 593 complaints, 237 urgent or high, average sentiment −0.42, and 93.3 percent confidence, with 514 active, 56 assigned, 4 escalated, and 19 resolved, are demonstration telemetry from the prototype database. They are not a live barangay caseload, not a new accuracy, and not a usability score. No timed study measured a shorter resolution time. The administrative Case Review photograph, with the recommendation and the override reason in one frame, is not in this copy.",
)

T6 = P(
    "Reading Table 6",
    "The table printed above is the balanced presentation of the complaint corpus. It is not the score of a classifier. Each of the five sectors is set at 23,500 records, and each sector is split 15 percent pure Bikol-Naga, 25 percent Filipino or Bikol-Tagalog, and 60 percent code-switched text. Those shares are equal because the corpus was built that way. They are not a count of how complaints arrive at a live barangay. Holding language apart from sector also blocks a shortcut in which the model treats pure vernacular as Peace and Order, or English loanwords as Public Infrastructure.",
    "Three counts in this chapter are three different cuts, and they must not be added together. The ingested file in the training notebook is 160,625 rows across 43,439 scenario families. Training uses 59,477 of those rows. Table 6 is the constructed 117,500-row balance. Tables 7 and 9 and Figures 4, 5, and 6 use the least-similar held-out split of 5,430 complaints. On that split Public Infrastructure has 573 cases and Public Safety has 1,624. A reader who treats 117,500, 160,625, and 5,430 as one test will mix a presentation table with a training file and with the score sheet.",
    "The records were built from barangay templates, ordinances, and dispute categories. One reviewer in Pili, Camarines Sur checked linguistic and procedural plausibility. Cohen’s kappa cannot be computed from one reviewer. Table 6 should be read beside Table 2 and Table 3. Table 2 is the 5,430-row test partition taken from the ingested file. Table 3 summarizes that file and the least-similar wording split. Table 6 is only the balance used so that sector and language are not the same signal.",
    "The practical consequence is narrow and it should stay narrow. Equal rows do not mean the five offices receive equal work, and the 60 percent code-switched share does not mean a field sample was drawn at that rate. The later accuracy figures are estimates on the least-similar wording of familiar offense titles. They are not estimates of how the same models would score the mix of complaints that a barangay desk actually receives in a week.",
)

T7 = P(
    "Reading Table 7",
    "The table printed above is the per-class score of the TF-IDF plus logistic regression edge model for sector. It was fit on 59,477 rows and scored on 5,430 least-similar complaints. It was right on 5,031 of them: 92.65 percent accuracy, macro precision 0.9214, macro recall 0.9180, and macro F1 0.9192. These counts are the raw model. Dashboard overrides are not included, and the 399 errors are 7.35 percent of the test.",
    "Health and Sanitation is the cleanest row: support 914, 896 correct, precision 0.9933, recall 0.9803, F1 0.9868. The other 18 were called Public Safety. Public Safety itself reaches F1 0.9523, with 1,527 of 1,624 correct, precision 0.9646 and recall 0.9403. Peace and Order stays balanced at F1 0.9155, precision 0.9148 and recall 0.9162, with 1,181 of 1,289 correct. The two weaker rows are the ones a secretary should watch. Others / General has precision 0.8546 and recall 0.9243, F1 0.8881, on support 1,030 with 952 correct. Public Infrastructure has the smallest support, 573, and the lowest recall, 0.8290, with 475 correct and 98 wrong, F1 0.8535.",
    "The errors sit on real overlaps, not on random labels. Eighty-three Peace and Order cases and 71 Infrastructure cases are called Others. Sixty-seven Others cases are called Peace and Order. Sixty-five Safety cases are called Infrastructure, and a smaller number of Infrastructure cases are called Safety, because a broken post or a streetlight is both a civil-works defect and a hazard. Figure 4 draws the same counts. This split still contains the offense titles in training. It is a least-similar wording test, not the withheld-title test in Table 10.",
    "For the desk, Others / General is the queue to audit first. Its recall is high and its precision is the lowest, so a complaint parked there may be a road, a light, or a dispute the model could not separate. Public Infrastructure is the queue to audit second, because 98 of its 573 test cases went somewhere else. Accuracy of 92.65 percent leans on the larger Safety and Peace supports. Macro F1 is the number that still sees the small row.",
)

F4 = P(
    "Reading Figure 4",
    "The matrix printed above is the same sector test as Table 7, on the same 5,430 least-similar complaints. The dark diagonal is large because the synthetic complaints repeat sector words. Health complaints talk about waste, stagnant water, and dengue, so that row is almost entirely correct, with only 18 of 914 sent to Public Safety. Public Safety’s correct cell is 1,527. The pale cells are the dual-nature complaints: 65 Safety cases land on Infrastructure, 83 Peace and Order cases and 71 Infrastructure cases land on Others, and 67 Others cases land on Peace and Order.",
    "A high score here means the model recognized a familiar offense said in a less typical way. It does not mean the model has seen a title that was held out of training. The 399 misses are why Specific Objective 3 keeps an officer override: the original prediction stays on the record, and the corrected label is stored with a reason. A fallen post, used later for the recommended action, is the kind of row the matrix splits. The wires are a safety hazard and the post itself is an infrastructure job. The matrix sends some of those cases each way. The officer screen is where that overlap is corrected.",
    "Macro F1, 0.9192, is the number that still sees the small Infrastructure row. Accuracy alone, 92.65 percent, leans on the larger Safety and Peace supports. Both numbers stay in the chapter. Neither one is a field accuracy, and neither one includes the cases an officer later retagged on the dashboard.",
)

F5 = P(
    "Reading Figure 5",
    "The matrix printed above is the sentiment test. The TF-IDF sentiment model, with the neutral class up-weighted on the validation split, is correct on 5,426 of 5,430 complaints. That is the 99.93 percent accuracy in this chapter, with macro F1 0.9662. The matrix is almost one dark cell because the classes were not equally present. Of the 5,430 complaints, 5,364 are Negative, which is 98.78 percent. Twenty-two are Neutral and 44 are Positive. Negative has 5,363 correct and one called Positive. Neutral has 21 correct and one called Negative. Positive has 42 correct and two called Neutral.",
    "An answer of Negative on every row would already reach 0.9877 accuracy and only 0.3313 macro F1. The 99.93 percent result is a small step above that majority answer. Macro F1 is the figure that still sees Neutral and Positive. One miss on either of those small classes moves precision sharply, so the score is not evidence of balanced three-class skill on live barangay text. The model is reliable at recognizing a complaint that is already written as a grievance. It has almost no Neutral or Positive cases on which to show that it can tell a clearance request, or a thank-you, from a complaint.",
    "Any later report of this result should print the three supports beside the accuracy: 5,364 Negative, 22 Neutral, and 44 Positive. The headline percentage alone overstates what the test measured. The same caution applies to the priority matrix on the next page, where the labels are produced by a rule rather than by a separate panel of officers.",
)

F6 = P(
    "Reading Figure 6",
    "The matrix printed above is the priority test. The model is correct on 5,247 of 5,430 complaints, 96.63 percent accuracy and 0.9581 macro F1. The correct cells are Urgent 2,105 of support 2,177, High 2,262 of support 2,311, Medium 817 of support 876, and Low 63 of support 66. Low’s F1 is 0.9545. The labels are not a separate human judgment. They are produced by the rule that combines sentiment, sector risk, and severity words. The model is reproducing that rule.",
    "The mistakes stay on the next tier. Urgent is sometimes called High, and High is sometimes called Medium. On this split, Urgent is never sent to Low, and High is never sent to Urgent. That pattern is what a threshold rule produces. It is not evidence that an officer would have chosen the same tier. The 500-record pilot in Table 8 is the warning from the smaller test: only 2 of 11 Urgent cases were recovered there, and 9 were called Low.",
    "During checks of the live prototype, some unscripted urgent wording was still placed below Urgent. That check was not a counted test, so it is not given a rate. Specific Objective 3 therefore keeps priority editable, with the reason stored. The 96.63 percent may be quoted only with the statement that the label was rule-derived. It should not be quoted as agreement with a barangay officer.",
    "The zero Urgent-to-Low cell is the reassuring one, and it is also the cell that did not survive the 500-record pilot or those uncounted live checks. The matrix can be shown as reproduction of the training rule. It cannot be shown as proof that an unscripted hazard will reach the urgent queue on its own. That is why the officer’s correction remains part of the result rather than a later wish.",
)

T8 = P(
    "Reading Table 8",
    "The table printed above is a pilot on 500 records, 350 for training and 150 for test, run before the full corpus. It is not the Specific Objective 2 result. Logistic regression beats random forest on every task. Sentiment reaches accuracy 0.8533 and macro F1 0.7485 for logistic regression, against 0.7800 and 0.6498 for random forest. Sector reaches 0.6133 and 0.6165, against 0.4733 and 0.4767. Priority reaches 0.6400 and 0.5528, against 0.5667 and 0.4311.",
    "The operational failure on this pilot is priority. Only 2 of 11 Urgent complaints were labeled Urgent. Nine were called Low. With 11 Urgent rows, one or two cases swing the recall, which is why the pilot cannot be the number a barangay quotes. The scores are also low because 350 short complaints do not give a tree ensemble enough repeated phrases, while a linear model can still use the sparse word counts. Specific Objective 2 is the 5,430-row comparison in Table 9 and the withheld-title comparison in Table 10.",
    "Both numbers stay in the chapter and they are not interchangeable. A reader who stops at Table 8 will think the system misses most urgent cases. That was true of the 150-row pilot. It is a different statement from Table 9, where the same family of linear model, scored on 5,430 least-similar complaints, reaches 0.9192 macro F1 for sector. The pilot is kept because it is the reason the edge model was not treated as finished at 500 rows.",
    "Where the printed pilot shows a dash for random-forest precision or recall, the cell was not logged. The dash is not a perfect score. The comparison that reports accuracy and macro F1 for all three models is Table 9, and it is a different test on a different number of rows. Quoting the pilot’s 0.6400 priority accuracy next to Table 9’s 92.65 percent sector accuracy, as if they measured the same thing, is the mix this page is here to stop.",
)

T9 = (
    "<h1>Reading Table 9 and Table 10</h1>"
    "<p>Table 9, printed above, is the Specific Objective 2 comparison on the same 5,430 least-similar sector complaints. XLM-RoBERTa reaches 92.69 percent accuracy and 0.9221 macro F1. mBERT reaches 92.56 percent and 0.9218. TF-IDF plus the linear classifier reaches 92.65 percent and 0.9192. The 0.0003 macro F1 gap between the two transformers is about 7 of 5,430 cases. No second random seed was run, so that gap is not a win for either model. Validation macro F1 was 0.9187 for XLM-RoBERTa and 0.9172 for mBERT. Training loss fell to about 0.004969 and 0.001468 while validation loss stayed near 0.694006 and 0.707686. The synthetic complaints carry strong sector words, so word counts pick them up about as well as a transformer.</p>"
    "<p class='note'>Table 10. N = 480. Twelve offense titles are absent from the fit. Supports: Health and Sanitation 40, Others / General 160, Peace and Order 120, Public Infrastructure 40, Public Safety 120.</p>"
    "<table><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th><th>Peace and Order F1</th><th>Health F1</th><th>Infrastructure F1</th></tr>"
    "<tr><td>TF-IDF + logistic regression</td><td>0.6979</td><td>0.7284</td><td>0.1159</td><td>1.000</td><td>1.000</td></tr>"
    "<tr><td>mBERT</td><td>0.7271</td><td>0.7072</td><td>0.5251</td><td>0.6441</td><td>0.8081</td></tr>"
    "<tr><td>XLM-RoBERTa</td><td>0.7042</td><td>0.6818</td><td>0.6137</td><td>0.6265</td><td>0.6111</td></tr></table>"
    "<p>Table 10 does not replace Table 9. Peace and Order is where the linear model collapses: F1 0.1159 and recall 0.0667 on 120 rows, because those withheld titles do not reuse the n-grams it memorized. mBERT’s Peace and Order F1 is 0.5251 and XLM-RoBERTa’s is 0.6137. Health and Infrastructure show a TF-IDF F1 of 1.0, but each has only 40 rows, so a perfect score there is a small sample. On familiar wording a barangay terminal can run the edge model. When the title itself was held out, Table 10 is the comparison that changes the reading. Neither table is a field accuracy.</p>"
    "<p>Per-class precision and recall for the two transformers were not given a separate table on the least-similar split. Table 7 remains the per-class sheet for the edge model only. A deployment sentence that survives both tables is a modest one. Familiar wording can stay on the terminal that runs TF-IDF. Wording whose offense title was never in the fit is the case for a machine that can run mBERT or XLM-RoBERTa, and even then Peace and Order is the class to watch. The 40-row perfect scores are not a deployment claim.</p>"
)

LANG = P(
    "Recommended action in Tagalog, Bikol-Naga, and English",
    "Specific Objective 1 does not stop at the three labels. After sector, sentiment, and priority are set, the case screen shows a recommended action beside the retrieved ordinance text. The language of that action follows the complaint. One closed-class Bikol-Naga word, such as igdi, kamo, or nin, selects Bikol-Naga even when the sentence also uses po or paki. Two or more Tagalog or Filipino markers select the Tagalog reply. Otherwise the reply is English. A code-switched complaint is answered in Tagalog unless a Bikol-Naga function word is present, in which case the reply is Bikol-Naga. If the resident has already chosen a language in the portal, that choice is kept when it does not conflict with the word check.",
    "When the complaint matches a known situation, the screen uses prepared steps for that situation in the chosen language and opens the ordinance section that belongs to the same situation. A fallen post is routed to the infrastructure section, not to a curfew provision, because the words poste, streetlight, and kuryente select the infrastructure pack before the ordinance search runs. Office names and form names stay in their official wording inside every reply. The steps on this page and the next are those prepared steps. They illustrate the routing. They are not a scored field sample, and no reply-language match rate was stored.",
    "Tagalog. (1) Ipadala ang naka-duty na Tanod sa natumbang poste sa loob ng 15 minuto, at ilayo ang mga residente sa mga kawad. (2) Lagyan ng hazard cone at caution tape ang paligid ng poste at ang kalsadang katabi nito. (3) Ipasa ang natumbang poste sa Barangay Infrastructure Committee at sa CASURECO II para iangat at ayusin. (4) Itala sa blotter ang lugar, ang sira, at ang oras, tapos sabihin sa residente kapag malinis na ang daan.",
    "Bikol-Naga. (1) Ipadaara an naka-duty na Tanod sa natumbang poste sa laog nin 15 minutos, asin ilayo an mga residente sa mga kawad. (2) Lagyan nin hazard cone asin caution tape an palibot kan poste asin an kalsadang kataid kaini. (3) Ipasa an natumbang poste sa Barangay Infrastructure Committee asin sa CASURECO II tanganing iangat asin ayuson. (4) Itala sa blotter an lugar, an sira, asin an oras, tapos sabihon sa residente kun malinis na an dalan.",
    "The English wording of the same four actions is on the next page, with the rule used when the complaint matches no prepared situation. Ordinance titles, the Katarungang Pambarangay form names, and the office names stay in their official wording inside every language. The screen does not translate those names. No log was kept of how often the language chosen by the word check matched the language a reader would have assigned, so that match is not given a percentage here.",
)

LANG2 = P(
    "English, and the reply when no prepared steps match",
    "English. (1) Send the on-duty Tanod to the fallen pole within 15 minutes and keep residents away from the wires. (2) Place hazard cones and caution tape around the fallen pole and the road beside it. (3) Endorse the fallen pole to the Barangay Infrastructure Committee and CASURECO II for lifting and repair. (4) Record the place, the damage, and the time in the barangay blotter, then tell the resident when the path is clear. What changes across the three blocks is the language of the steps. What does not change is the action: send the on-duty Tanod, keep residents away from the wires, mark the post and the road, endorse the repair, and write the blotter. The officer can replace the recommendation. The original prediction is kept.",
    "If the complaint does not match a prepared situation, locally hosted Llama 3 drafts four numbered steps from the retrieved ordinance excerpt alone. The instruction forbids offices, penalties, and laws that are not in the excerpt. English complaints keep that draft. Filipino and Tagalog complaints send the English draft through NLLB-200, which has a Tagalog target. Central Bikol is not in that checkpoint, so a Bikol-Naga reply is drafted by Llama 3 directly. If that draft does not contain Bikol-Naga words, it is not shown. The same rule rejects a Filipino draft that comes back in English.",
    "One official in Pili, Camarines Sur reviewed whether retrieved provisions were contextually plausible. That review is not Cohen’s kappa, and library RAGAS scores for faithfulness, answer relevance, and context precision were not logged. No counted reply-language audit was kept, so no match rate is reported. A Bikol-Naga draft that fails the word check is not shown, and a Filipino draft that comes back in English is not shown either. The resident then does not receive a percentage. The resident receives the steps that passed the check, or no generated steps from that path.",
    "Taken with the tables above, the three objectives sit in one place. Objective 1 is the pipeline and this case-level recommendation in the complaint’s language. Objective 2 is Table 9 when the offense wording is familiar and Table 10 when the title itself is withheld. Objective 3 is the dashboard: the legal context, the queues, the officer’s correction, and the resident screens on the following pages. The card totals remain demonstration telemetry. Chapter 5 can treat the system as a working decision-support prototype only with those limits still in force.",
    "The officer who replaces a step does not erase the generated text. Both the model’s sector, sentiment, and priority and the corrected labels stay on the case, with the reason. The ordinance excerpt stays beside the steps so the legal basis can be read in the same view. That is the whole of the recommendation result: a language-matched action, a retrieved provision, and a human correction. It is not a scored match rate, and it is not a RAGAS percentage.",
)

SHOT7 = P(
    "Figure 7 is the working resident screen, not the initial sketch in Chapter 3. A resident may continue as a guest or sign in. The greeting accepts a complaint in Bikol-Naga, Filipino, English, or a mix. The five chips under the form are a hint, Health and Sanitation, Public Safety, Public Infrastructure, Peace and Order, and Others / General, and free text is accepted without a chip. On submit, the case receives a Case ID and a private PIN. The side panel, enlarged on the next page, is where sector, sentiment, language, and confidence appear after filing.",
    "The same build is what Specific Objective 3 reports as the implemented portal. Dark mode covers this screen, including the recommended-action card on the official side. On a phone the queue becomes a list of cards and the navigation scrolls sideways. Nothing on this figure is a new accuracy. The empty Case ID and the Ready status are the guest screen before a complaint is filed. The demonstration totals cited above, 593 complaints and 237 urgent or high, are the prototype database, not this empty session.",
    "What a reader should be able to point to on this figure is the guest entry, the five sector chips, the free-text field, and the side panel waiting for a Case ID and a PIN. The recommended action in Tagalog, Bikol-Naga, or English is the text produced for a filed complaint, not a label printed on the empty guest screen. Figure 8 and Figure 9 enlarge the form and that side panel.",
    cap="Figure 7. Implemented resident portal, dark theme.",
)


def main():
    doc = pymupdf.open(SRC)
    header = pymupdf.open()
    header.insert_pdf(doc, from_page=88, to_page=88)
    sources = {
        "t6": (clip_of(doc, 86), pymupdf.Rect(0, 418, 612, 648)),
        "t7": (clip_of(doc, 89), pymupdf.Rect(0, 400, 612, 575)),
        "f4": (clip_of(doc, 92), pymupdf.Rect(0, 300, 612, 632)),
        "f5": (clip_of(doc, 94), pymupdf.Rect(0, 316, 612, 650)),
        "f6": (clip_of(doc, 96), pymupdf.Rect(0, 206, 612, 540)),
        "t8": (clip_of(doc, 98), pymupdf.Rect(0, 362, 612, 640)),
        "t9": (clip_of(doc, 100), pymupdf.Rect(0, 82, 612, 190)),
    }
    start = next(i for i, p in enumerate(doc) if "three corpus cuts" in (p.get_text() or ""))
    end = start
    while end < doc.page_count:
        head = " ".join((doc[end].get_text() or "").split()[:14])
        if end > start and ("Notes" in head or "CHAPTER 5" in (doc[end].get_text() or "")[:400]):
            break
        end += 1
    print("drop short pages", start + 1, "to", end)
    for i in range(end - 1, start - 1, -1):
        doc.delete_page(i)

    # Fill the chapter ending so it does not stop halfway down the page.
    gov = next(i for i, p in enumerate(doc) if "barangay governance" in (p.get_text() or "") and "traceable" in (p.get_text() or ""))
    print("fill pdf", gov + 1)
    spare, scale = write(doc[gov], DASH, 468, 734)
    if scale < 0.98:
        print("  WARNING dashboard fill scaled")

    pages = [
        ("t6", 210, T6),
        ("t7", 170, T7),
        ("f4", 230, F4),
        ("f5", 230, F5),
        ("f6", 220, F6),
        ("t8", 190, T8),
        ("t9", 115, T9),
    ]
    at = gov + 1
    for key, max_h, story in pages:
        src, clip = sources[key]
        page = new_page(doc, at, header)
        y = place_clip(page, src, clip, 98, max_h) + 8
        spare, scale = write(page, story, y, 734)
        print(f"  {key} page {at + 1}")
        at += 1

    for story, name in ((LANG, "lang"), (LANG2, "lang2")):
        page = new_page(doc, at, header)
        spare, scale = write(page, story, 102, 734)
        print(f"  {name} page {at + 1}")
        at += 1

    # Figure 7, then the form and the side panel on the following page.
    page = new_page(doc, at, header)
    page.insert_image(pymupdf.Rect(108, 98, 504, 360), filename=str(FIG / "resident_portal.jpg"), keep_proportion=True)
    write(page, SHOT7, 368, 734)
    print("  fig7 page", at + 1)
    at += 1

    page = new_page(doc, at, header)
    page.insert_image(pymupdf.Rect(78, 98, 534, 240), filename=str(FIG / "shot_form.jpg"), keep_proportion=True)
    page.insert_image(pymupdf.Rect(78, 250, 250, 720), filename=str(FIG / "shot_side.jpg"), keep_proportion=True)
    page.insert_htmlbox(
        pymupdf.Rect(262, 250, 540, 734),
        P(
            "Figure 8, above, is the complaint form. The chips are Health and Sanitation, Public Safety, Public Infrastructure, Peace and Order, and Others / General. The resident may type without a chip, in Bikol-Naga, Filipino, English, or a mix.",
            "Figure 9, at the left, is the side panel of the same screen. Before a complaint is filed the Case ID, sector, sentiment, language, and confidence are empty and the status is Ready. After filing, those fields take the model’s reading and the tracking PIN is shown once. The PIN is the resident’s key for that case. It is not a staff password.",
            "These two details are the parts of Figure 7 that a full-width print makes small. Together they are the resident half of Specific Objective 3. The official case review, with the ordinance beside the steps and the override reason, is implemented and is not photographed here. Figures 1 and 2 remain the initial design.",
            "A filed complaint is what fills the empty fields. Sector, sentiment, language, and confidence replace the dashes, and the tracking PIN is the value the resident keeps. Until that filing, the panel is the ready state shown here. The recommendation in three languages is produced for the filed case. It is not printed on this empty guest view.",
            cap="Figure 8. The form. Figure 9. Case overview and tracking.",
        ),
        css=CSS,
    )
    print("  fig8-9 page", at + 1)

    renumber(doc)
    doc.save(OUT, garbage=1, deflate=True, use_objstms=0)
    print("wrote", OUT, "pages", doc.page_count)


if __name__ == "__main__":
    main()
