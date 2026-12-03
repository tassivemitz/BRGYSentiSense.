"""Insert the post-defense manuscript revisions into the FOD PDF.

Green text is added or replacement text. Numbers are taken from the defense
PDF and from models/manuscript_gap_report.json. Nothing is invented.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pymupdf
from reportlab.lib.colors import Color, white
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    ListFlowable,
    ListItem,
    KeepTogether,
)

ROOT = Path("/home/lawrenceatienza/Alfonso/Barangay Sentisense/BRGYSentiSense")
SRC = ROOT / "FOD manuscript.pdf"
BACKUP = ROOT / "FOD manuscript (final defense original).pdf"
OUT = ROOT / "FOD manuscript.pdf"
FIG = ROOT / "manuscript_figures"
RESIDENT = FIG / "resident_portal.jpg"
ADMIN = FIG / "admin_dashboard.jpg"
ADDON = FIG / "_addon_pages.pdf"

GREEN = Color(0.04, 0.42, 0.20)
RULE = Color(0.55, 0.75, 0.60)
HEAD_BG = Color(0.90, 0.96, 0.92)


def styles():
    body = ParagraphStyle(
        "gbody",
        fontName="Times-Roman",
        fontSize=10.5,
        leading=14,
        textColor=GREEN,
        alignment=TA_JUSTIFY,
        spaceAfter=8,
    )
    h = ParagraphStyle(
        "gh",
        fontName="Times-Bold",
        fontSize=12.5,
        leading=16,
        textColor=GREEN,
        spaceBefore=8,
        spaceAfter=6,
    )
    title = ParagraphStyle(
        "gt",
        fontName="Times-Bold",
        fontSize=13.5,
        leading=17,
        textColor=GREEN,
        spaceAfter=8,
    )
    small = ParagraphStyle(
        "gsm",
        fontName="Times-Italic",
        fontSize=9,
        leading=12,
        textColor=GREEN,
        spaceAfter=8,
    )
    cell = ParagraphStyle(
        "gcell",
        fontName="Times-Roman",
        fontSize=8.5,
        leading=11,
        textColor=GREEN,
        alignment=TA_LEFT,
    )
    return body, h, title, small, cell


def P(text, style):
    return Paragraph(text, style)


def green_table(data, col_widths):
    _, _, _, _, cell = styles()
    wrapped = [[P(str(c), cell) for c in row] for row in data]
    table = Table(wrapped, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
                ("TEXTCOLOR", (0, 0), (-1, -1), GREEN),
                ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, RULE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def build_addon(path: Path):
    body, h, title, small, _ = styles()
    doc = SimpleDocTemplate(
        str(path),
        pagesize=letter,
        leftMargin=0.85 * inch,
        rightMargin=0.85 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.65 * inch,
        title="Chapter 4 additions",
    )
    story = []

    def add_page(blocks):
        story.extend(blocks)
        story.append(Spacer(1, 6))

    # --- after Table 6 ---
    add_page(
        [
            P("Added after the final defense. Green text is new.", small),
            P("Why Table 6 looks perfectly even", title),
            P(
                "Table 6 answers the data half of Specific Objectives 1 and 2. It is the balanced presentation of the complaint corpus, not the score of a classifier. Each of the five sectors is set at 23,500 records, and each sector is split 15 percent pure Bikol-Naga, 25 percent Filipino or Bikol-Tagalog, and 60 percent code-switched text. Those shares are equal because the corpus was built that way. They are not a claim that live barangay complaints arrive in equal numbers.",
                body,
            ),
            P(
                "The equal layout has a modeling purpose. If one sector were written mostly in English and another mostly in pure Bikol-Naga, a model could predict the sector from the language instead of from the complaint. Holding the language mix the same in every sector blocks that shortcut. The 60/25/15 mix is the study’s account of how residents in Naga City and Camarines Sur actually mix Bikol-Naga, Filipino, and English. It is a design choice for the benchmark, not a census of the 27 barangays.",
                body,
            ),
            P(
                "Table 6 must not be read as the test set behind the confusion matrices. The matrices use the least-similar held-out split of 5,430 complaints. On that split Public Infrastructure has 573 cases and Public Safety has 1,624. The ingested file in the training notebook is 160,625 rows across 43,439 scenario families. Training uses 59,477 rows. Table 6’s 117,500 is the balanced table printed for this chapter. The three counts describe three different cuts of the work, and only the 5,430-row cut is what Tables 7 and 9 and Figures 4, 5, and 6 score.",
                body,
            ),
            P(
                "The records are synthetic. They were written from barangay templates, ordinances, and dispute categories, then checked for contextual plausibility by one barangay official from Pili. That review does not produce Cohen’s kappa, and it does not turn the table into a field sample.",
                body,
            ),
        ]
    )
    story.append(NextPage())

    # --- after Figure 4 / Table 7 ---
    add_page(
        [
            P("Why Table 7 and Figure 4 look strong, and where they break", title),
            P(
                "Table 7 and Figure 4 answer Specific Objective 1 for sector routing, using the TF-IDF plus logistic regression edge model. The model was fit on 59,477 rows and scored on 5,430 least-similar complaints. It was right on 5,031 of them: 92.65 percent accuracy and 0.9192 macro F1. The matrix is the raw model. Dashboard overrides are not in these counts.",
                body,
            ),
            P(
                "The dark diagonal is large because the synthetic complaints repeat sector words. Health complaints talk about waste, stagnant water, and dengue. Safety complaints talk about fire and immediate hazards. Those words are stable enough for word counts to separate the classes. Health is 896 correct out of 914, with the other 18 predicted as Public Safety. Safety is 1,527 correct out of 1,624.",
                body,
            ),
            P(
                "The pale cells are not random. They sit where the sectors share a real situation. Public Infrastructure is the smallest support, 573 cases, and 98 of them are wrong. Sixty-five actual Safety cases are predicted as Infrastructure, and six Infrastructure cases are predicted as Safety, because a broken post or streetlight is both a civil-works defect and a hazard. Others / General is the catch-all: its precision is 0.8546 while its recall is 0.9243. The matrix shows why. Eighty-three Peace and Order cases and 71 Infrastructure cases are predicted as Others, and 67 Others cases are predicted as Peace and Order. The model pulls borderline wording into the general queue, and it also lets general wording leak back into Peace and Order.",
                body,
            ),
            P(
                "This is a least-similar wording split, not an unseen-offense test. The offense titles still occur in training. The test cases are the family wordings farthest from the family centroid, capped at one row per family. A high score here means the model recognizes a familiar offense said in a less typical way. It does not mean the model can name an offense title that was withheld from training. That harder comparison is added with Table 9.",
                body,
            ),
            P(
                "For the barangay, Health and Safety can be queued by the edge model with few misses. Infrastructure and Others should be read by a person before a notice goes out. The remaining 399 errors, 7.35 percent, are why Specific Objective 3 keeps a human override on the dashboard.",
                body,
            ),
        ]
    )
    story.append(NextPage())

    # --- after Figure 5 ---
    add_page(
        [
            P("Why Figure 5 is almost a single dark cell", title),
            P(
                "Figure 5 answers Specific Objective 1 for sentiment. The TF-IDF sentiment model is correct on 5,426 of 5,430 complaints, which is the 99.93 percent accuracy reported in this chapter, with macro F1 0.9662. The matrix shows the three classes were not equally present.",
                body,
            ),
            P(
                "Negative accounts for 5,364 of the 5,430 rows, or 98.78 percent. The model labels 5,363 of those Negative and sends 1 to Positive. Neutral has 22 rows: 21 are correct and 1 is called Negative. Positive has 44 rows: 42 are correct and 2 are called Neutral. One mistake on Neutral or Positive moves precision a lot, because the support is that small. A classifier that always answered Negative would already be right on about 98.77 percent of this split and would have a macro F1 near 0.33, because it would miss Neutral and Positive entirely. The 99.93 percent accuracy is only a small step above that majority baseline. The macro F1 is higher because the few Neutral and Positive rows are mostly recovered, not because the test was a balanced three-class exam.",
                body,
            ),
            P(
                "The complaints are resident grievances, so the synthetic set is built to be mostly negative. That matches the task, and it also inflates accuracy. The chapter’s macro F1 is the fairer summary, and even that F1 rests on 22 and 44 rows. Live messages that are short, polite, or mixed will not look like this matrix.",
                body,
            ),
        ]
    )
    story.append(NextPage())

    # --- after Figure 6 ---
    add_page(
        [
            P("Why Figure 6 is accurate and still not independent judgment", title),
            P(
                "Figure 6 answers Specific Objective 1 for priority. The priority model is correct on 5,247 of 5,430 complaints, 96.63 percent accuracy and 0.9581 macro F1. The four labels are Urgent, High, Medium, and Low. On this split the correct cells are Urgent 2,105, High 2,262, Medium 817, and Low 63.",
                body,
            ),
            P(
                "The off-diagonal cells are almost all one step away. High is called Medium 47 times. Medium is called High 56 times. Urgent is called High 55 times and Medium 17 times. High is never called Urgent, and Urgent is never called Low. Low has only 66 cases, so its three errors move the class rate more than the same count would move High.",
                body,
            ),
            P(
                "Those numbers are high because the priority label is not a separate human judgment. It is produced from the sentiment label, the sector’s risk, and severity words. The classifier is learning a rule that the dataset already applied. Neighboring tiers share many of the same words, so the mistakes stay next to the right tier. A perfect diagonal here would mean the model reproduced the rule, not that an officer independently agreed.",
                body,
            ),
            P(
                "The 500-record pilot in Table 8 is the warning. There, only 2 of 11 Urgent cases were recovered. The larger matrix is more stable, and it is still a synthetic rule. During checks of the live prototype, some unscripted urgent wording was still placed below Urgent. That check was not a counted test, so it is not given a rate here. Specific Objective 3 therefore keeps priority editable by the officer, with the reason stored.",
                body,
            ),
        ]
    )
    story.append(NextPage())

    # --- after Table 8 ---
    add_page(
        [
            P("Why Table 8 is low, and why it is not the Specific Objective 2 result", title),
            P(
                "Table 8 is a pilot on 500 records, 350 for training and 150 for test, before the full corpus. It compares two bag-of-words models on sector, sentiment, and priority. Logistic regression beats random forest on every task: sentiment accuracy 0.8533 and macro F1 0.7485, sector accuracy 0.6133 and macro F1 0.6165, priority accuracy 0.6400 and macro F1 0.5528. Random forest sector accuracy is 0.4733.",
                body,
            ),
            P(
                "The scores are low because 350 short complaints do not give a tree ensemble enough repeated phrases, while a linear model can still use the sparse word counts. The operational failure is priority. Only 2 of 11 Urgent complaints were labeled Urgent, and 9 were labeled Low. With 11 Urgent and 15 Neutral rows, one or two cases swing the recall. That is why this table cannot be the result for Specific Objective 2. Specific Objective 2 is the 5,430-row comparison in Table 9, plus the qualitative review of the retrieval pipeline. Table 8 only explains why the study did not stop at the classical baseline and why a safety check remains in front of the officer.",
                body,
            ),
        ]
    )
    story.append(NextPage())

    # --- after Table 9 ---
    _, _, _, _, cell = styles()
    unseen = [
        ["Model", "Accuracy", "Macro F1", "Peace & Order F1", "Health F1", "Infrastructure F1"],
        ["TF-IDF + logistic regression", "0.6979", "0.7284", "0.1159", "1.0000", "1.0000"],
        ["mBERT", "0.7271", "0.7072", "0.5251", "0.6441", "0.8081"],
        ["XLM-RoBERTa", "0.7042", "0.6818", "0.6137", "0.6265", "0.6111"],
    ]
    add_page(
        [
            P("Why Table 9 shows a near tie, and what that tie does not prove", title),
            P(
                "Table 9 is the Specific Objective 2 comparison on the same 5,430 least-similar sector complaints. XLM-RoBERTa reaches 92.69 percent accuracy and 0.9221 macro F1. mBERT reaches 92.56 percent and 0.9218. TF-IDF plus the linear classifier reaches 92.65 percent and 0.9192. The 0.0003 macro F1 gap between the two transformers is about 7 of 5,430 cases. No second random seed was run, so that gap is not a significant win for either model.",
                body,
            ),
            P(
                "The tie has a data reason. The synthetic complaints carry strong sector words such as drainage, sanitation, noise, and clearance. Word counts pick those up about as well as a transformer. Both fine-tuned encoders also memorized the templates: training loss fell to about 0.004969 and 0.001468 while validation loss stayed near 0.694006 and 0.707686. Held-out macro F1 can stay high while the model is over-confident on patterns it has seen. Per-class precision and recall were tabulated for the TF-IDF model in Table 7. They were not given a separate table for the two transformer checkpoints.",
                body,
            ),
            P(
                "Least-similar wording is not the same test as a withheld offense title. The logged unseen-offense check holds out 12 offense titles, with no title shared between fit and test, and scores 480 complaints. Macro F1 falls to 0.7284 for TF-IDF plus logistic regression, 0.7072 for mBERT, and 0.6818 for XLM-RoBERTa. Peace and Order is the collapse for the linear model: F1 0.1159, recall 0.0667, on 120 rows, because those withheld titles do not reuse the n-grams the model memorized. Health and Infrastructure show TF-IDF F1 of 1.0, but each has only 40 rows, so a perfect score there is a small-sample result. This table is an added result. It does not replace Table 9.",
                body,
            ),
            green_table(unseen, [145, 58, 58, 78, 58, 78]),
            Spacer(1, 8),
            P(
                "Added table. Sector scores when 12 offense titles are withheld from training. N = 480. Supports: Health &amp; Sanitation 40, Others / General 160, Peace &amp; Order 120, Public Infrastructure 40, Public Safety 120. These are not the Table 9 numbers.",
                small,
            ),
            P(
                "For deployment, Specific Objective 2 therefore supports a hardware choice rather than a single winner. A barangay terminal can run the TF-IDF edge model. A machine with a GPU can run mBERT or XLM-RoBERTa when the wording is less like the templates. Neither Table 9 nor the withheld-title table is a field accuracy.",
                body,
            ),
            P(
                "The retrieval half of Specific Objective 2 stays qualitative, as written in this chapter. One barangay official from Pili reviewed contextual plausibility. Library RAGAS scores for faithfulness, answer relevance, and context precision were not logged, and Cohen’s kappa cannot be computed from one reviewer. The reply-language blank in this chapter is closed above: a counted match rate was not retained, so none is reported.",
                body,
            ),
        ]
    )
    story.append(NextPage())

    # --- before Chapter 5: SO3 expansion ---
    add_page(
        [
            P("Specific Objective 3, continued. What the dashboard actually does", title),
            P(
                "The dashboard section above is short because it reported demonstration totals and then stopped. This addition walks the implemented Flet interface against Specific Objective 3: legal context beside the recommendation, a priority queue, sentiment trend, and a place for the user to rate or correct the model. The screens are the current resident portal and the administrative portal, including the dark theme and the layout used on a phone.",
                body,
            ),
            P(
                "Resident side. A resident can continue as a guest or sign in. The intake box accepts Bikol-Naga, Filipino, English, or a mix, which is the language range in Specific Objectives 1 and 2. Five sector chips are offered as a hint, and the resident can also type freely. On submit, the case receives a Case ID and a private tracking PIN. The side panel shows sector, sentiment, language, and confidence for the open case. Private tracking asks for both the Case ID and the PIN. The privacy line states that guest complaints stay private. Names, phone numbers, and marked addresses are scrubbed before storage. Text that does not carry a marker, such as a bare personal name, is not claimed to be removed.",
                body,
            ),
            P(
                "Official side. Staff enter through Official Login. The header is the Barangay Decision Support System, with the role, a light and dark switch, and navigation for the dashboard, case queue, case review, sentiment trend, feedback logs, sector reports, precedents, validation, settings, and a return to the resident portal. The dashboard cards show total complaints, urgent and high cases, average sentiment, model confidence, and the lifecycle counts. The sector chart uses the same five sectors as the classifier. These cards are demonstration telemetry from the prototype database. The figures already printed in this chapter, 593 complaints, 237 urgent or high, average sentiment −0.42, and 93.3 percent average confidence, plus 514 active, 56 assigned, 4 escalated, and 19 resolved, are that demonstration. They are not a count of a live barangay and they are not a new accuracy result.",
                body,
            ),
        ]
    )
    story.append(NextPage())
    add_page(
        [
            P("How an officer corrects the model", title),
            P(
                "Specific Objective 3 requires the user to be able to say the model was wrong. Case review shows the complaint, the predicted sector, sentiment, and priority, and the recommended action with the retrieved ordinance text beside it. An override asks for a reason. The original prediction and the officer’s label are both kept, with an audit entry. That is the human layer in front of the 399 sector errors in Table 7 and the priority mistakes that stay on a neighboring tier in Figure 6.",
                body,
            ),
            P(
                "The validation panel records a rubric rather than a single thumbs up. The officer can score the case on the provided 1-to-5 items. The panel does not display a Cohen’s kappa, because one reviewer cannot produce one. It does not display a RAGAS percentage, because those library scores were not logged. Empty evaluation stays empty.",
                body,
            ),
            P(
                "On a narrow screen the case queue becomes a vertical list of cards instead of a wide table, so the same queue can be read on a phone. The resident and official headers shorten on that width and the navigation scrolls sideways. Dark mode covers the gateway, the resident portal, the recommended-action card, and the validation notes. These are interface facts. They are not usability-test scores.",
                body,
            ),
            P(
                "What Specific Objective 3 does not yet include. No System Usability Scale was collected. No timed study measured a shorter resolution time. No multi-barangay rater study was run. The sentiment trend and the sector chart describe the cases stored in the prototype, including synthetic demonstration rows. They should be read as a working decision-support screen, which is what the objective asked to build, and not as an impact evaluation.",
                body,
            ),
        ]
    )
    story.append(NextPage())
    add_page(
        [
            P("How the three objectives sit together", title),
            P(
                "Specific Objective 1 is the pipeline: sector, sentiment, and priority, then a case-level recommendation from Llama 3 over the local ordinance index. Table 7 and Figures 4, 5, and 6 are that pipeline’s edge-model scores. The recommendation step is the retrieval section. It was reviewed by one official and was not given a library RAGAS score.",
                body,
            ),
            P(
                "Specific Objective 2 is the comparison of mBERT, XLM-RoBERTa, and the TF-IDF linear baseline on Bikol-Naga, Filipino, and English text, using accuracy and macro precision, recall, and F1, plus a qualitative look at retrieval. Table 9 is the least-similar wording comparison. The added table is the withheld-title comparison. The two must stay apart. The qualitative review, the missing kappa, and the missing RAGAS scores are the retrieval half of the same objective.",
                body,
            ),
            P(
                "Specific Objective 3 is the Flet dashboard that shows the legal context, the queues, the sentiment trend, and the officer’s correction. The screens now match that objective. The numbers on the cards remain demonstration telemetry. Chapter 5 can treat the system as a working decision-support prototype with those limits still in force.",
                body,
            ),
        ]
    )

    def _footer(canvas, doc_):
        canvas.saveState()
        canvas.setFillColor(GREEN)
        canvas.setFont("Times-Italic", 8)
        canvas.drawString(0.85 * inch, 0.42 * inch, "Added after the final defense. Green text is new. The three specific objectives are unchanged.")
        canvas.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)


class NextPage:
    """Marker consumed while splitting the story into page groups is unnecessary.

    reportlab's PageBreak is used instead; this placeholder is replaced below.
    """


def build_addon_fixed(path: Path):
    """Build the addon, using real page breaks between the prepared groups."""
    from reportlab.platypus import PageBreak

    # Reuse build by transforming NextPage into PageBreak inside build_addon.
    # Implemented by locally patching the name used above.
    global NextPage
    NextPage = PageBreak
    build_addon(path)


def replace_figure(doc, page_index, xref, image_path: Path):
    if not image_path.exists():
        return False
    doc[page_index].replace_image(xref, filename=str(image_path))
    return True


def green_caption(page, y, text):
    rect = pymupdf.Rect(108, y, 540, y + 22)
    page.insert_textbox(
        rect,
        text,
        fontsize=8,
        fontname="times-italic",
        color=(0.04, 0.42, 0.20),
        align=0,
    )


def close_language_blank(page):
    rect = pymupdf.Rect(108, 328, 545, 424)
    page.add_redact_annot(rect, fill=(1, 1, 1))
    page.apply_redactions()
    page.insert_textbox(
        rect,
        "Revision. A counted reply-language audit was not kept, so no match rate is reported. "
        "The prototype still chooses the reply language from the complaint. That choice was not "
        "scored on a saved set of Bikol-Naga, Filipino, and English complaints.",
        fontsize=10,
        fontname="times-roman",
        color=(0.04, 0.42, 0.20),
        align=pymupdf.TEXT_ALIGN_JUSTIFY,
    )


def main():
    if not BACKUP.exists():
        shutil.copy2(SRC, BACKUP)
    build_addon_fixed(ADDON)
    doc = pymupdf.open(SRC)
    resident_ok = replace_figure(doc, 71, 876, RESIDENT)
    admin_ok = replace_figure(doc, 72, 886, ADMIN)
    if resident_ok:
        green_caption(
            doc[71],
            330,
            "Revised after the final defense. Figure 1 is the current resident portal.",
        )
    if admin_ok:
        green_caption(
            doc[72],
            668,
            "Revised after the final defense. Figure 2 is the current administrative dashboard.",
        )
    close_language_blank(doc[103])

    addon = pymupdf.open(ADDON)
    for i, page in enumerate(addon):
        head = " ".join((page.get_text() or "").split())[:90]
        print(f"addon {i}: {head}")
    # Insert from the end so earlier page indexes stay valid.
    # Addon page order must match this list.
    # 0 Table 6, 1 Fig 4, 2 Fig 5, 3 Fig 6, 4 Table 8, 5 Table 9, 6-8 SO3
    inserts = [
        (110, list(range(6, addon.page_count))),
        (101, [5]),
        (99, [4]),
        (97, [3]),
        (95, [2]),
        (93, [1]),
        (87, [0]),
    ]
    for index, pages in inserts:
        doc.insert_pdf(addon, from_page=pages[0], to_page=pages[-1], start_at=index)
    tmp = FIG / "_revised.pdf"
    doc.save(tmp, garbage=4, deflate=True)
    shutil.move(tmp, OUT)
    print("pages", doc.page_count, "resident", resident_ok, "admin", admin_ok, "addon", addon.page_count)


if __name__ == "__main__":
    main()
