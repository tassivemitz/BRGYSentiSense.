"""Put the Chapter 4 and Chapter 5 revisions into the manuscript format.

Black Times text, the school header, and the discussion under the section
it belongs to. No green pages and no revision banners.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pymupdf

ROOT = Path("/home/lawrenceatienza/Alfonso/Barangay Sentisense/BRGYSentiSense")
SRC = ROOT / "FOD manuscript.pdf"
RESIDENT = ROOT / "manuscript_figures" / "resident_portal.jpg"
ADMIN = ROOT / "manuscript_figures" / "admin_case_review.jpg"

CSS = """
body { font-family: "Times New Roman", Times, serif; font-size: 12pt;
       text-align: justify; color: black; line-height: 1.28; }
h1 { font-family: "Times New Roman", Times, serif; font-size: 12pt;
     font-style: italic; font-weight: bold; text-align: left;
     margin: 0 0 8pt 0; }
p { text-indent: 18pt; margin: 0 0 8pt 0; }
p.cap { text-indent: 0; text-align: center; font-weight: bold; font-style: italic;
        font-size: 11pt; margin: 4pt 0 2pt 0; }
p.sub { text-indent: 0; text-align: center; font-style: italic; font-weight: normal;
        font-size: 10pt; margin: 0 0 8pt 0; }
p.hang { text-indent: 0; margin: 0 0 4pt 0; }
"""

BODY = pymupdf.Rect(108, 108, 540, 735)


def html(title: str, *paragraphs: str) -> str:
    parts = [f"<h1>{title}</h1>"] if title else []
    for paragraph in paragraphs:
        parts.append(f"<p>{paragraph}</p>")
    return "".join(parts)


def page_of(doc, text: str, lo: int = 0, hi: int | None = None) -> int:
    stop = doc.page_count if hi is None else hi
    for i in range(lo, stop):
        if text in (doc[i].get_text() or ""):
            return i
    raise SystemExit(f"Missing anchor: {text}")


def last_page_of(doc, text: str, lo: int, hi: int) -> int:
    found = None
    for i in range(lo, hi):
        if text in (doc[i].get_text() or ""):
            found = i
    if found is None:
        raise SystemExit(f"Missing anchor: {text}")
    return found


def stamp_header(page, header_doc):
    page.show_pdf_page(
        pymupdf.Rect(0, 0, 612, 96),
        header_doc,
        0,
        clip=pymupdf.Rect(0, 0, 612, 96),
    )


def write_html(page, story: str, box: pymupdf.Rect = BODY):
    spare, scale = page.insert_htmlbox(box, story, css=CSS)
    if scale < 0.98:
        print(f"  scaled {scale:.2f}: {story[4:48]!r}")
    return box.y1 - spare


def make_page(doc, header_doc, index: int, story: str, image: Path | None = None, caption: str = ""):
    page = doc.new_page(pno=index, width=612, height=792)
    stamp_header(page, header_doc)
    if image is None or not image.exists():
        write_html(page, story)
        return
    bottom = write_html(page, story, pymupdf.Rect(108, 108, 540, 250))
    top = bottom + 8
    rect = pymupdf.Rect(120, top, 492, top + 232)
    page.insert_image(rect, filename=str(image), keep_proportion=True)
    cap_box = pymupdf.Rect(108, rect.y1 + 4, 540, rect.y1 + 48)
    write_html(page, f"<p class='cap'>{caption}</p>", cap_box)


def delete_green(doc):
    doomed = [
        i
        for i in range(doc.page_count)
        if "Added after the final defense" in (doc[i].get_text() or "")
    ]
    for i in reversed(doomed):
        doc.delete_page(i)
    print("removed green pages", len(doomed))


def redact_phrase(page, phrase: str):
    hits = page.search_for(phrase)
    for rect in hits:
        page.add_redact_annot(rect, fill=(1, 1, 1))
    if hits:
        page.apply_redactions(images=0)
    return len(hits)


def replace_word(page, old: str, new: str):
    hits = page.search_for(old)
    if not hits:
        return 0
    words = page.get_text("words")
    for rect in hits:
        page.add_redact_annot(rect, fill=(1, 1, 1))
    page.apply_redactions(images=0)
    for rect in hits:
        nxt = min((w[0] for w in words if w[0] > rect.x1 + 1 and abs(w[1] - rect.y0) < 4), default=rect.x1 + 36)
        box = pymupdf.Rect(rect.x0 - 0.4, rect.y0 - 1.2, min(nxt - 0.8, rect.x0 + 220), rect.y1 + 1.5)
        leftover = page.insert_textbox(box, new, fontsize=12, fontname="times-roman", color=(0, 0, 0), align=0)
        if leftover < 0:
            page.insert_textbox(box, new, fontsize=10.5, fontname="times-roman", color=(0, 0, 0), align=0)
    return len(hits)


def replace_token(page, old: str, new: str, neighbor: str):
    words = page.get_text("words")
    hits = []
    for i, word in enumerate(words):
        if word[4] != old:
            continue
        window = " ".join(w[4] for w in words[max(0, i - 6): i + 4])
        if neighbor in window:
            hits.append(word)
    for word in hits:
        page.add_redact_annot(pymupdf.Rect(word[:4]), fill=(1, 1, 1))
    if hits:
        page.apply_redactions(images=0)
    for word in hits:
        page.insert_text((word[0], word[3] - 1), new, fontsize=12, fontname="times-roman", color=(0, 0, 0))
    return len(hits)


def drop_green(page):
    """Remove highlighted revision notes. The discussion is rewritten in the chapter."""
    hits = []
    data = page.get_text("dict")
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                if span.get("color", 0) in (0, 16777215):
                    continue
                if span["text"].strip():
                    hits.append(pymupdf.Rect(span["bbox"]))
    for rect in hits:
        page.add_redact_annot(rect, fill=(1, 1, 1))
    if hits:
        page.apply_redactions(images=0)
    return len(hits)


def fix_small_text(doc):
    replacements = [
        ("divince", "divine"),
        ("evluation", "evaluation"),
        ("Retrival-Augmented", "Retrieval-Augmented"),
        ("Retrival", "Retrieval"),
        ("sumons", "summons"),
        ("Figure 4.1", "Figure 4"),
        ("Figure 4.2", "Figure 5"),
        ("Figure 4.3", "Figure 6"),
        ("Figures 3.1 and 3.2", "Figures 1 and 2"),
        ("Figures 3.1", "Figures 1"),
    ]
    for i, page in enumerate(doc):
        dropped = drop_green(page)
        if dropped:
            print(f"  p{i+1} dropped {dropped} green spans")
        n = replace_token(page, "4.2),", "5),", "ure")
        if n:
            print(f"  p{i+1} Figure 4.2 -> Figure 5 x{n}")
        n = replace_token(page, "4.3),", "6),", "Figure")
        if n:
            print(f"  p{i+1} Figure 4.3 -> Figure 6 x{n}")
        n = replace_token(page, "3.1", "1", "Figures")
        if n:
            print(f"  p{i+1} Figure 3.1 -> Figure 1 x{n}")
        n = replace_token(page, "3.2),", "2),", "and")
        if n:
            print(f"  p{i+1} Figure 3.2 -> Figure 2 x{n}")
        for old, new in replacements:
            n = replace_word(page, old, new)
            if n:
                print(f"  p{i+1} {old!r} -> {new!r} x{n}")
        # "thi study" on the acknowledgments page is the broken "this study".
        if "thi study" in (page.get_text() or ""):
            n = replace_word(page, "thi study", "this study")
            print(f"  p{i+1} thi study x{n}")


DATASET = html(
    "4.1 How the three corpus cuts differ",
    "Table 6 is the balanced presentation of the complaint corpus. It is not the score of a classifier. Each of the five sectors is set at 23,500 records, and each sector is split 15 percent pure Bikol-Naga, 25 percent Filipino or Bikol-Tagalog, and 60 percent code-switched text. Those shares are equal because the corpus was built that way. They are not a claim that live barangay complaints arrive in equal numbers. Holding language apart from sector also blocks a shortcut in which the model treats pure vernacular as Peace and Order, or English loanwords as Public Infrastructure.",
    "Three counts in this chapter are three different cuts, and they must not be read as one test. The ingested file in the training notebook is 160,625 rows across 43,439 scenario families. Training uses 59,477 of those rows. Table 6 prints the balanced 117,500-row table. Tables 7 and 9 and Figures 4, 5, and 6 use the least-similar held-out split of 5,430 complaints. On that split Public Infrastructure has 573 cases and Public Safety has 1,624. The records were built from barangay templates, ordinances, and dispute categories. One reviewer in Pili, Camarines Sur checked linguistic and procedural plausibility. Cohen&rsquo;s kappa cannot be computed from one reviewer.",
)

SECTOR = html(
    "Reading Figure 4 with Table 7",
    "Table 7 and Figure 4 answer Specific Objective 1 for sector routing. The TF-IDF plus logistic regression edge model was fit on 59,477 rows and scored on 5,430 least-similar complaints. It was right on 5,031 of them: 92.65 percent accuracy and 0.9192 macro F1. These counts are the raw model. Dashboard overrides are not included.",
    "The dark diagonal is large because the synthetic complaints repeat sector words. Health complaints talk about waste, stagnant water, and dengue, so Health and Sanitation reaches F1 0.9868 (896 of 914 correct; the other 18 were called Public Safety). Public Safety reaches F1 0.9523 (1,527 of 1,624). The pale cells sit where the sectors share a real situation. Public Infrastructure is the smallest support, 573 cases, and 98 of them are wrong. Sixty-five actual Safety cases are called Infrastructure, and six Infrastructure cases are called Safety, because a broken post or streetlight is both a civil-works defect and a hazard. Others / General is the catch-all: precision 0.8546 and recall 0.9243. Eighty-three Peace and Order cases and 71 Infrastructure cases are called Others, and 67 Others cases are called Peace and Order.",
    "This is a least-similar wording split, not an unseen-offense test. The offense titles still occur in training. A high score means the model recognizes a familiar offense said in a less typical way. The remaining 399 errors, 7.35 percent, are why Specific Objective 3 keeps an officer override. The harder withheld-title comparison is Table 10.",
)

SENTIMENT = html(
    "Reading Figure 5",
    "Figure 5 answers Specific Objective 1 for sentiment. The TF-IDF sentiment model, with the neutral class up-weighted on the validation split, is correct on 5,426 of 5,430 complaints. That is the 99.93 percent accuracy in this chapter, with macro F1 0.9662. The matrix is almost one dark cell because the classes were not equally present: 5,364 complaints are Negative (98.78 percent), 22 are Neutral, and 44 are Positive. Negative has 5,363 correct and one called Positive. Neutral has 21 correct and one called Negative. Positive has 42 correct and two called Neutral.",
    "An answer of Negative on every row would already reach 0.9877 accuracy and only 0.3313 macro F1. The 99.93 percent result is a small step above that majority answer. Macro F1 is the figure that still sees Neutral and Positive. One miss on either of those small classes moves precision sharply. The score is not evidence of balanced three-class skill on live barangay text.",
)

PRIORITY = html(
    "Reading Figure 6",
    "Figure 6 answers Specific Objective 1 for priority. The model is correct on 5,247 of 5,430 complaints, 96.63 percent accuracy and 0.9581 macro F1. The correct cells are Urgent 2,105, High 2,262, Medium 817, and Low 63. The labels are not a separate human judgment. They are produced by the rule that combines sentiment, sector risk, and severity words. The model is therefore reproducing that rule.",
    "The mistakes stay on the next tier. Urgent is sometimes called High, and High is sometimes called Medium. On this split, Urgent is never sent to Low, and High is never sent to Urgent. That pattern is what a threshold rule produces. It is not evidence that an officer would have chosen the same tier. The 500-record pilot in Table 8 is the warning: only 2 of 11 Urgent cases were recovered there, and 9 were called Low. During checks of the live prototype, some unscripted urgent wording was still placed below Urgent. That check was not a counted test, so it is not given a rate. Specific Objective 3 therefore keeps priority editable, with the reason stored.",
)

PILOT = html(
    "Why Table 8 is not the Specific Objective 2 result",
    "Table 8 is a pilot on 500 records, 350 for training and 150 for test, before the full corpus. Logistic regression beats random forest on every task: sentiment accuracy 0.8533 and macro F1 0.7485, sector accuracy 0.6133 and macro F1 0.6165, priority accuracy 0.6400 and macro F1 0.5528. Random forest sector accuracy is 0.4733. The scores are low because 350 short complaints do not give a tree ensemble enough repeated phrases, while a linear model can still use the sparse word counts.",
    "The operational failure is priority. Only 2 of 11 Urgent complaints were labeled Urgent. With 11 Urgent rows and 15 Neutral rows, one or two cases swing the recall. Specific Objective 2 is the 5,430-row comparison in Table 9, the withheld-title comparison in Table 10, and the qualitative review of retrieval. Table 8 only explains why the study did not stop at the small classical pilot.",
)

BENCHMARK = html(
    "4.3 Why Table 9 is a near tie",
    "Table 9 is the Specific Objective 2 comparison on the same 5,430 least-similar sector complaints. XLM-RoBERTa reaches 92.69 percent accuracy and 0.9221 macro F1. mBERT reaches 92.56 percent and 0.9218. TF-IDF plus the linear classifier reaches 92.65 percent and 0.9192. The 0.0003 macro F1 gap between the two transformers is about 7 of 5,430 cases. No second random seed was run, so that gap is not a significant win for either model.",
    "The tie has a data reason. The synthetic complaints carry strong sector words such as drainage, sanitation, noise, and clearance. Word counts pick those up about as well as a transformer. Both fine-tuned encoders also memorized the templates: training loss fell to about 0.004969 and 0.001468 while validation loss stayed near 0.694006 and 0.707686. Per-class precision and recall were tabulated for the TF-IDF model in Table 7. They were not given a separate table for the two transformer checkpoints. Least-similar wording is not the same test as a withheld offense title. That comparison is Table 10.",
)

TABLE10 = html(
    "Table 10. Sector scores when the offense title is withheld",
    "Table 10 holds out 12 offense titles, with no title shared between fit and test, and scores 480 complaints. Supports are Health and Sanitation 40, Others / General 160, Peace and Order 120, Public Infrastructure 40, and Public Safety 120. Macro F1 falls to 0.7284 for TF-IDF plus logistic regression (accuracy 0.6979), 0.7072 for mBERT (accuracy 0.7271), and 0.6818 for XLM-RoBERTa (accuracy 0.7042).",
    "Peace and Order is the collapse for the linear model: F1 0.1159 and recall 0.0667 on 120 rows, because those withheld titles do not reuse the n-grams the model memorized. mBERT Peace and Order F1 is 0.5251 and XLM-RoBERTa is 0.6137. Health and Infrastructure show a TF-IDF F1 of 1.0, but each has only 40 rows, so a perfect score there is a small sample. mBERT Health F1 is 0.6441 and Infrastructure F1 is 0.8081. XLM-RoBERTa Health F1 is 0.6265 and Infrastructure F1 is 0.6111. Table 10 does not replace Table 9. For deployment, a barangay terminal can run the TF-IDF edge model, and a machine with a GPU can run mBERT or XLM-RoBERTa when the wording is less like the templates. Neither table is a field accuracy.",
)

REPLY_A = html(
    "Recommended action in Bikol-Naga, Tagalog, and English",
    "Specific Objective 1 does not stop at the three labels. After sector, sentiment, and priority are set, the case screen shows a recommended action beside the retrieved ordinance text. The language of that action follows the complaint. One closed-class Bikol-Naga word, such as igdi, kamo, or nin, selects Bikol-Naga even when the sentence also uses po or paki. Two or more Tagalog or Filipino markers select the Tagalog reply. Otherwise the reply is English. A code-switched complaint is answered in Tagalog unless a Bikol-Naga function word is present, in which case the reply is Bikol-Naga. If the resident has already chosen a language in the portal, that choice is kept when it does not conflict with the word check.",
    "When the complaint matches a known situation, the screen uses prepared steps for that situation in the chosen language and opens the ordinance section that belongs to the same situation. A fallen post is routed to the infrastructure section, not to a curfew provision, because the words poste, streetlight, and kuryente select the infrastructure pack before the ordinance search runs. The same four actions are written three times. Office names and form names stay in their official wording inside every reply. The next page prints the prepared steps for that one situation. They illustrate the language routing. They are not a scored field sample.",
)

REPLY_STEPS = html(
    "Prepared steps for one fallen post, in three languages",
    "Tagalog. (1) Ipadala ang naka-duty na Tanod sa natumbang poste sa loob ng 15 minuto, at ilayo ang mga residente sa mga kawad. (2) Lagyan ng hazard cone at caution tape ang paligid ng poste at ang kalsadang katabi nito. (3) Ipasa ang natumbang poste sa Barangay Infrastructure Committee at sa CASURECO II para iangat at ayusin. (4) Itala sa blotter ang lugar, ang sira, at ang oras, tapos sabihin sa residente kapag malinis na ang daan.",
    "Bikol-Naga. (1) Ipadaara an naka-duty na Tanod sa natumbang poste sa laog nin 15 minutos, asin ilayo an mga residente sa mga kawad. (2) Lagyan nin hazard cone asin caution tape an palibot kan poste asin an kalsadang kataid kaini. (3) Ipasa an natumbang poste sa Barangay Infrastructure Committee asin sa CASURECO II tanganing iangat asin ayuson. (4) Itala sa blotter an lugar, an sira, asin an oras, tapos sabihon sa residente kun malinis na an dalan.",
    "English. (1) Send the on-duty Tanod to the fallen pole within 15 minutes and keep residents away from the wires. (2) Place hazard cones and caution tape around the fallen pole and the road beside it. (3) Endorse the fallen pole to the Barangay Infrastructure Committee and CASURECO II for lifting and repair. (4) Record the place, the damage, and the time in the barangay blotter, then tell the resident when the path is clear.",
)

REPLY_B = html(
    "How a reply is produced when no prepared steps match",
    "If the complaint does not match a prepared situation, locally hosted Llama 3 drafts four numbered steps from the retrieved ordinance excerpt alone. The instruction forbids offices, penalties, and laws that are not in the excerpt. English complaints keep that draft. Filipino complaints send the English draft through NLLB-200, which has a Tagalog target, and the screen shows the Tagalog steps. Central Bikol is not in that NLLB-200 checkpoint, so a Bikol-Naga reply is drafted by Llama 3 directly. If that draft does not contain Bikol-Naga words, it is not shown. The same rule rejects a Filipino draft that comes back in English.",
    "The same complaint can therefore produce three different sentences and one action. What changes is the language of the steps. What does not change is the ordinance placed beside them, the sector, and the requirement that an officer can replace the recommendation. A counted reply-language audit was not kept, so no match rate is reported. The choice of language was not scored on a saved set of Bikol-Naga, Filipino, and English complaints. One official in Pili, Camarines Sur reviewed whether retrieved provisions were contextually plausible. That review is not Cohen&rsquo;s kappa, and library RAGAS scores for faithfulness, answer relevance, and context precision were not logged.",
)

DASH_BEFORE = html(
    "4.4 The implemented dashboard",
    "Specific Objective 3 is a result, so the working screens are shown here. Figures 1 and 2 in Chapter 3 remain the initial design. Figure 7 is the resident portal used for the results. A resident may continue as a guest or sign in, and may write in Bikol-Naga, Filipino, English, or a mix. Five sector chips are a hint; free text is also accepted. On submit, the case receives a Case ID and a private tracking PIN. The side panel shows sector, sentiment, language, and confidence. Marked names, phone numbers, and addresses are scrubbed before storage. A bare name with no marker is not claimed to be removed.",
)

DASH_AFTER = html(
    "",
    "The administrative case review shows the complaint, the predicted sector, sentiment, and priority, and the recommended action in the complaint&rsquo;s language with the retrieved ordinance text beside it. An override asks for a reason. The original prediction and the officer&rsquo;s label are both kept. The validation panel is a 1-to-5 rubric. It does not display a kappa or a RAGAS percentage, because those scores were not produced. On a phone the queue becomes a list of cards, and the navigation scrolls sideways. Dark mode covers the login, the resident portal, the recommended-action card, and the validation notes.",
    "The dashboard cards that report 593 complaints, 237 urgent or high, average sentiment &minus;0.42, and 93.3 percent confidence, with 514 active, 56 assigned, 4 escalated, and 19 resolved, are demonstration telemetry from the prototype database. They are not a count of a live barangay and they are not a new accuracy. No System Usability Scale was collected, and no timed study measured a shorter resolution time.",
)

SYNTH = html(
    "4.5 How the three objectives sit together",
    "Specific Objective 1 is the pipeline: sector, sentiment, and priority, then a case-level recommendation. Table 7 and Figures 4, 5, and 6 are the edge-model scores. The recommendation is the retrieval section above. It answers in Bikol-Naga, Filipino, or English, it was reviewed by one official, and it was not given a library RAGAS score.",
    "Specific Objective 2 is the comparison of mBERT, XLM-RoBERTa, and the TF-IDF linear baseline on Bikol-Naga, Filipino, and English text, using accuracy and macro precision, recall, and F1, plus a qualitative look at retrieval. Table 9 is the least-similar wording comparison. Table 10 is the withheld-title comparison. The two stay apart. The missing kappa and the missing RAGAS scores are the retrieval half of the same objective.",
    "Specific Objective 3 is the Flet dashboard that shows the legal context, the queues, the sentiment trend, and the officer&rsquo;s correction. Figure 7 is the resident side of that objective. The numbers on the cards remain demonstration telemetry. Chapter 5 can treat the system as a working decision-support prototype with those limits still in force.",
)

FINDINGS = html(
    "Withheld titles, sentiment skew, and the reply language",
    "The findings above should be read with three limits that the headline percentages do not show. First, Table 9 is a near tie on familiar offense wording. Table 10, where 12 offense titles are withheld, is the result that belongs beside it: macro F1 falls to 0.7284, 0.7072, and 0.6818, and the linear model&rsquo;s Peace and Order F1 falls to 0.1159. Second, the 99.93 percent sentiment accuracy is only a small step above always answering Negative, which already scores 0.9877 accuracy and 0.3313 macro F1. Third, the recommended action follows the complaint&rsquo;s language, but no counted match rate was stored for Bikol-Naga, Filipino, and English replies.",
)

CONCLUSIONS = html(
    "What the scores do and do not conclude",
    "The three objectives are met as a working prototype. The system can sort a code-switched complaint into sector, sentiment, and priority, then place a retrieved ordinance beside steps written in the complaint&rsquo;s language. It cannot be left to file the case alone. The 399 sector errors and the priority mistakes that stay on a neighboring tier are why the officer&rsquo;s override is part of the result.",
    "There is no practical winner among mBERT, XLM-RoBERTa, and the TF-IDF edge model on familiar wording. A barangay terminal can run the edge model. A machine with a GPU can run either transformer when the wording is less like the templates. The sentiment conclusion has to carry the class counts: 5,364 of 5,430 complaints are Negative. The dashboard conclusion is that the interface asked for by Specific Objective 3 is present, including the three-language recommendation, and that the card totals are demonstration telemetry rather than an impact evaluation.",
)

RECS = html(
    "What should be measured next",
    "The next sector test should use complaints whose offense title was not in training, with enough rows in Peace and Order, Public Infrastructure, and Public Safety to see whether the overlap in Figure 4 survives outside the templates. The 40-row perfect scores in Table 10 should not be used as a deployment claim. Sentiment should be reported with the class counts beside the accuracy, and a future set needs more Neutral and Positive complaints before the macro F1 is treated as balanced three-class skill.",
    "Priority labels should be assigned by officers on real complaints before the 96.63 percent is treated as triage judgment. Retrieved ordinance passages and the Llama 3 reply should be saved case by case, in the language the screen actually showed, before any RAGAS percentage or reply-language match rate is printed. One reviewer can check whether a reply is plausible. One reviewer cannot produce Cohen&rsquo;s kappa. A pilot can use the override log already stored by the dashboard, keep both labels, and avoid treating the demonstration card totals as the barangay&rsquo;s caseload.",
)


def renumber(doc):
    start = None
    for i, page in enumerate(doc):
        for w in page.get_text("words"):
            if w[4] == "1" and w[1] < 88 and w[0] > 480:
                start = i
                break
        if start is not None:
            break
    if start is None:
        print("no arabic start; page numbers left as copied")
        return
    print("arabic page 1 is PDF", start + 1)
    for i, page in enumerate(doc):
        if i < start:
            continue
        expected = str(1 + (i - start))
        nums = [
            w
            for w in page.get_text("words")
            if w[4].isdigit() and w[1] < 88 and w[0] > 480
        ]
        if not nums:
            continue
        w = nums[-1]
        if w[4] == expected:
            continue
        page.add_redact_annot(
            pymupdf.Rect(w[0] - 2, w[1] - 1, w[2] + 8, w[3] + 1),
            fill=(1, 1, 1),
        )
        page.apply_redactions(images=0)
        page.insert_text(
            (510, w[3] - 1),
            expected,
            fontsize=12,
            fontname="times-roman",
            color=(0, 0, 0),
        )


def header_number(page) -> str:
    nums = [
        w[4]
        for w in page.get_text("words")
        if w[4].isdigit() and w[1] < 88 and w[0] > 480
    ]
    return nums[-1] if nums else ""


def split_before_heading(doc, header_doc, heading, lo=0):
    """Keep the heading at the top of its own page so new pages can sit in front of it."""
    idx = page_of(doc, heading, lo)
    page = doc[idx]
    split_y = None
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            text = "".join(span["text"] for span in line["spans"])
            if heading[:28] in text:
                split_y = line["bbox"][1] - 8
                break
        if split_y is not None:
            break
    if split_y is None or split_y < 160:
        print("heading stays", heading, "y", split_y, flush=True)
        return idx
    src = pymupdf.open()
    src.insert_pdf(doc, from_page=idx, to_page=idx)
    top = doc.new_page(pno=idx, width=612, height=792)
    stamp_header(top, header_doc)
    clip = pymupdf.Rect(0, 92, 612, split_y)
    top.show_pdf_page(pymupdf.Rect(0, 96, 612, 96 + clip.height), src, 0, clip=clip)
    bot = doc.new_page(pno=idx + 1, width=612, height=792)
    stamp_header(bot, header_doc)
    clip2 = pymupdf.Rect(0, split_y, 612, 760)
    bot.show_pdf_page(pymupdf.Rect(0, 96, 612, 96 + clip2.height), src, 0, clip=clip2)
    doc.delete_page(idx + 2)
    src.close()
    print("split before", heading, "at y", round(split_y, 1))
    return idx + 1


def _set_list_number(page, old: str, new: str):
    if not new or old == new:
        return
    for word in page.get_text("words"):
        if word[4] == old and word[0] > 500 and word[1] < 400:
            page.add_redact_annot(pymupdf.Rect(word[:4]), fill=(1, 1, 1))
            page.apply_redactions(images=0)
            page.insert_text((528, word[3] - 1), new, fontsize=12, fontname="times-roman", color=(0, 0, 0))
            print(f"  list {old} -> {new}")
            return


def _caption_number(doc, marker: str, lo: int) -> str:
    for i in range(lo, doc.page_count):
        text = doc[i].get_text() or ""
        if marker in text and not text.startswith("LIST OF"):
            return header_number(doc[i])
    return ""


def add_list_lines(doc):
    """Point the front-matter lists at the pages the body now uses."""
    table_page = figure_page = None
    for i, page in enumerate(doc):
        text = page.get_text() or ""
        if text.startswith("LIST OF TABLES"):
            table_page = i
        elif text.startswith("LIST OF FIGURES"):
            figure_page = i
    ch4 = page_of(doc, "CHAPTER 4")
    if table_page is not None:
        _set_list_number(page := doc[table_page], "77", _caption_number(doc, "Table 6", ch4))
        _set_list_number(doc[table_page], "80", _caption_number(doc, "Table 7", ch4))
        _set_list_number(doc[table_page], "89", _caption_number(doc, "Table 8", ch4))
        _set_list_number(doc[table_page], "91", _caption_number(doc, "Table 9", ch4))
        table10 = _caption_number(doc, "Table 10. Sector scores", ch4)
        if table10:
            doc[table_page].insert_text(
                (125.6, 336),
                "Table 10   Sector scores when 12 offense titles are withheld (N = 480)",
                fontsize=11,
                fontname="times-roman",
            )
            doc[table_page].insert_text((528, 336), table10, fontsize=12, fontname="times-roman")
            print("listed Table 10 on printed", table10)
    if figure_page is not None:
        _set_list_number(doc[figure_page], "83", _caption_number(doc, "Figure 4:", ch4))
        _set_list_number(doc[figure_page], "85", _caption_number(doc, "Figure 5:", ch4))
        _set_list_number(doc[figure_page], "87", _caption_number(doc, "Figure 6:", ch4))
        figure7 = _caption_number(doc, "Figure 7.", ch4)
        if figure7:
            doc[figure_page].insert_text(
                (125.6, 250),
                "Figure 7   Implemented resident portal",
                fontsize=11,
                fontname="times-roman",
            )
            doc[figure_page].insert_text((528, 250), figure7, fontsize=12, fontname="times-roman")
            print("listed Figure 7 on printed", figure7)


def main():
    safety = ROOT / "manuscript_figures" / "_before_restyle.pdf"
    if not safety.exists():
        shutil.copy(SRC, safety)
    doc = pymupdf.open(SRC)
    header = pymupdf.open()
    header.insert_pdf(doc, from_page=89, to_page=89)
    delete_green(doc)
    fix_small_text(doc)

    ch4 = page_of(doc, "CHAPTER 4")
    # Later heading first, so the earlier page index does not move.
    split_before_heading(doc, header, "Flet-Based Administrative Dashboard", ch4)
    split_before_heading(doc, header, "RAG Pipeline Retrieval Quality", ch4)
    ch4 = page_of(doc, "CHAPTER 4")
    flet_at = page_of(doc, "Flet-Based Administrative Dashboard", ch4)
    rag_at = page_of(doc, "RAG Pipeline Retrieval Quality", ch4)
    ch5 = page_of(doc, "CHAPTER 5", ch4)
    groups = [
        (page_of(doc, "Table 6", ch4) + 1, [DATASET]),
        (page_of(doc, "Figure 4:", ch4) + 1, [SECTOR]),
        (page_of(doc, "Figure 5:", ch4) + 1, [SENTIMENT]),
        (page_of(doc, "Figure 6:", ch4) + 1, [PRIORITY]),
        (page_of(doc, "only 2 of 11", ch4), [PILOT]),
        (rag_at, [BENCHMARK, TABLE10]),
        (flet_at, [REPLY_A, REPLY_STEPS, REPLY_B]),
        (
            page_of(doc, "The Flet-based decision support dashboard achieved", ch4) + 1,
            [DASH_BEFORE, DASH_AFTER],
        ),
        (ch5, [SYNTH]),
        (page_of(doc, "Conclusions", ch5), [FINDINGS]),
        (page_of(doc, "Recommendations", ch5), [CONCLUSIONS]),
        (page_of(doc, "Future work should evaluate", ch5) + 1, [RECS]),
    ]
    figure_at = groups[7][0]
    ordered = sorted(enumerate(groups), key=lambda item: (item[1][0], item[0]), reverse=True)
    for _, (index, stories) in ordered:
        for story in reversed(stories):
            image = RESIDENT if index == figure_at and story is DASH_BEFORE else None
            caption = "Figure 7. Implemented resident portal." if image else ""
            make_page(doc, header, index, story, image, caption)
        print("inserted", len(stories), "at", index)

    renumber(doc)
    add_list_lines(doc)
    tmp = ROOT / "manuscript_figures" / "_formatted.pdf"
    doc.save(tmp, garbage=4, deflate=True, use_objstms=0)
    shutil.move(tmp, SRC)
    print("pages", doc.page_count)


if __name__ == "__main__":
    main()
