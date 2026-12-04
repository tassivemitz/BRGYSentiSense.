"""Rebuild the short added pages: solid header, full text, green for new material."""

from __future__ import annotations

import shutil
from pathlib import Path

import pymupdf

ROOT = Path("/home/lawrenceatienza/Alfonso/Barangay Sentisense/BRGYSentiSense")
SRC = ROOT / "FOD-manuscript-OPEN-THIS.pdf"
FONT = "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"
FONTI = "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf"
FONTB = "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"
SHOT = ROOT / "manuscript_figures" / "resident_portal.jpg"
GREEN = (0.04, 0.42, 0.18)
WASH = (0.90, 0.97, 0.92)

CSS = """
body { font-family: "Liberation Serif", "Times New Roman", Times, serif;
       font-size: 12pt; color: #0B6B32; text-align: justify; line-height: 1.32; }
h1 { font-family: "Liberation Serif", "Times New Roman", Times, serif;
     font-size: 12pt; font-style: italic; font-weight: bold; color: #0B6B32;
     text-align: left; margin: 0 0 8pt 0; }
p { text-indent: 16pt; margin: 0 0 8pt 0; }
p.cap { text-indent: 0; text-align: center; font-weight: bold; font-style: italic; }
"""
CSS_BLACK = CSS.replace("#0B6B32", "#000000")


def html(title, *paragraphs):
    parts = [f"<h1>{title}</h1>"] if title else []
    parts += [f"<p>{p}</p>" for p in paragraphs]
    return "".join(parts)


def header_num(page):
    nums = [w[4] for w in page.get_text("words") if w[4].isdigit() and w[1] < 92 and w[0] > 470]
    return nums[-1] if nums else ""


def clear(page):
    page.add_redact_annot(pymupdf.Rect(0, 0, 612, 792), fill=(1, 1, 1))
    page.apply_redactions(images=1)
    for annot in list(page.annots() or []):
        if annot.type[0] == 12:
            page.delete_annot(annot)


def stamp(page, header_doc, number):
    page.show_pdf_page(pymupdf.Rect(0, 0, 612, 96), header_doc, 0, clip=pymupdf.Rect(0, 0, 612, 96))
    page.draw_rect(pymupdf.Rect(500, 58, 575, 90), color=(1, 1, 1), fill=(1, 1, 1), width=0)
    page.insert_text((528 if len(number) < 3 else 520, 78), number, fontfile=FONT, fontsize=12, color=(0, 0, 0))


def write_body(page, story, black=False, image=False):
    top = 108
    if not black:
        page.draw_rect(pymupdf.Rect(80, 102, 560, 748), color=WASH, fill=WASH, width=0)
    if image:
        box = pymupdf.Rect(108, top, 540, 300)
        spare, scale = page.insert_htmlbox(box, story, css=CSS if not black else CSS_BLACK)
        bottom = box.y1 - spare
        rect = pymupdf.Rect(126, bottom + 8, 486, bottom + 230)
        page.insert_image(rect, filename=str(SHOT), keep_proportion=True)
        cap = pymupdf.Rect(108, rect.y1 + 2, 540, rect.y1 + 28)
        page.insert_htmlbox(cap, "<p class='cap'>Figure 7. Implemented resident portal.</p>", css=CSS)
        return scale
    spare, scale = page.insert_htmlbox(pymupdf.Rect(108, top, 540, 742), story, css=CSS if not black else CSS_BLACK)
    return scale


PAGES = {}

PAGES[87] = html(
    "4.1 How the three corpus cuts differ",
    "Table 6 is the balanced presentation of the complaint corpus. It is not the score of a classifier. Each of the five sectors is set at 23,500 records, and each sector is split 15 percent pure Bikol-Naga, 25 percent Filipino or Bikol-Tagalog, and 60 percent code-switched text. Those shares are equal because the corpus was built that way. They are not a count of how complaints arrive at a live barangay. Holding language apart from sector also blocks a shortcut in which the model treats pure vernacular as Peace and Order, or English loanwords as Public Infrastructure.",
    "Three counts in this chapter are three different cuts. The ingested file in the training notebook is 160,625 rows across 43,439 scenario families. Training uses 59,477 of those rows. Table 6 prints the balanced 117,500-row table. Tables 7 and 9 and Figures 4, 5, and 6 use the least-similar held-out split of 5,430 complaints. On that split Public Infrastructure has 573 cases and Public Safety has 1,624. The records were built from barangay templates, ordinances, and dispute categories. One reviewer in Pili, Camarines Sur checked linguistic and procedural plausibility. Cohen&rsquo;s kappa cannot be computed from one reviewer.",
    "Table 6 should be read beside Table 2 and Table 3, not in place of them. Table 2 is the 5,430-row test partition taken from the 160,625-row file. Table 3 is the summary of the ingested corpus and the least-similar wording split. Table 6 is the constructed balance used so that sector and language are not the same signal. A reader who treats 117,500, 160,625, and 5,430 as one test will mix a presentation table with a training file and with the score sheet. The tables above keep those three cuts apart.",
    "This green block, at the end of Chapter 4, is the discussion added after the final defense. The black pages above are the chapter as defended, in their original order. These green pages explain Table 6, Figures 4, 5, and 6, the pilot in Table 8, the near tie in Table 9, the withheld titles in Table 10, the recommended action in Tagalog, Bikol-Naga, and English, and the implemented resident portal.",
)

PAGES[94] = html(
    "Reading Figure 4 with Table 7",
    "Table 7 and Figure 4 answer Specific Objective 1 for sector routing. The TF-IDF plus logistic regression edge model was fit on 59,477 rows and scored on 5,430 least-similar complaints. It was right on 5,031 of them: 92.65 percent accuracy and 0.9192 macro F1. These counts are the raw model. Dashboard overrides are not included.",
    "The dark diagonal is large because the synthetic complaints repeat sector words. Health complaints talk about waste, stagnant water, and dengue, so Health and Sanitation reaches F1 0.9868 (896 of 914 correct; the other 18 were called Public Safety). Public Safety reaches F1 0.9523 (1,527 of 1,624). The pale cells sit where the sectors share a real situation. Public Infrastructure is the smallest support, 573 cases, and 98 of them are wrong. Sixty-five actual Safety cases are called Infrastructure, and six Infrastructure cases are called Safety, because a broken post or streetlight is both a civil-works defect and a hazard. Others / General is the catch-all: precision 0.8546 and recall 0.9243. Eighty-three Peace and Order cases and 71 Infrastructure cases are called Others, and 67 Others cases are called Peace and Order.",
    "This is a least-similar wording split, not an unseen-offense test. The offense titles still occur in training. A high score means the model recognizes a familiar offense said in a less typical way. The remaining 399 errors, 7.35 percent, are why Specific Objective 3 keeps an officer override. The harder withheld-title comparison is Table 10.",
    "Figure 4 is therefore strong where the complaint names its own sector, and weaker where one physical problem belongs to two offices. A fallen post is the example used later in the recommended-action pages: the wires are a safety hazard, and the post itself is an infrastructure job. The matrix sends some of those cases each way. The officer screen is the place where that overlap is corrected.",
)

PAGES[97] = html(
    "Reading Figure 5",
    "Figure 5 answers Specific Objective 1 for sentiment. The TF-IDF sentiment model, with the neutral class up-weighted on the validation split, is correct on 5,426 of 5,430 complaints. That is the 99.93 percent accuracy in this chapter, with macro F1 0.9662. The matrix is almost one dark cell because the classes were not equally present: 5,364 complaints are Negative (98.78 percent), 22 are Neutral, and 44 are Positive. Negative has 5,363 correct and one called Positive. Neutral has 21 correct and one called Negative. Positive has 42 correct and two called Neutral.",
    "An answer of Negative on every row would already reach 0.9877 accuracy and only 0.3313 macro F1. The 99.93 percent result is a small step above that majority answer. Macro F1 is the figure that still sees Neutral and Positive. One miss on either of those small classes moves precision sharply. The score is not evidence of balanced three-class skill on live barangay text.",
    "The practical reading for the barangay desk is narrow. The model is reliable at recognizing a complaint that is already written as a grievance. It has almost no Neutral and Positive cases on which to show that it can tell a clearance request or a thank-you from a complaint. Any later report of this result should print 5,364 Negative, 22 Neutral, and 44 Positive beside the accuracy. The headline percentage alone overstates what the test measured.",
)

PAGES[100] = html(
    "Reading Figure 6",
    "Figure 6 answers Specific Objective 1 for priority. The model is correct on 5,247 of 5,430 complaints, 96.63 percent accuracy and 0.9581 macro F1. The correct cells are Urgent 2,105, High 2,262, Medium 817, and Low 63. The labels are not a separate human judgment. They are produced by the rule that combines sentiment, sector risk, and severity words. The model is therefore reproducing that rule.",
    "The mistakes stay on the next tier. Urgent is sometimes called High, and High is sometimes called Medium. On this split, Urgent is never sent to Low, and High is never sent to Urgent. That pattern is what a threshold rule produces. It is not evidence that an officer would have chosen the same tier. The 500-record pilot in Table 8 is the warning: only 2 of 11 Urgent cases were recovered there, and 9 were called Low.",
    "During checks of the live prototype, some unscripted urgent wording was still placed below Urgent. That check was not a counted test, so it is not given a rate. Specific Objective 3 therefore keeps priority editable, with the reason stored. The 96.63 percent may be quoted only with the statement that the label was rule-derived. It should not be quoted as agreement with a barangay officer.",
)

PAGES[103] = html(
    "Why Table 8 is not the Specific Objective 2 result",
    "Table 8 is a pilot on 500 records, 350 for training and 150 for test, before the full corpus. Logistic regression beats random forest on every task: sentiment accuracy 0.8533 and macro F1 0.7485, sector accuracy 0.6133 and macro F1 0.6165, priority accuracy 0.6400 and macro F1 0.5528. Random forest sector accuracy is 0.4733. The scores are low because 350 short complaints do not give a tree ensemble enough repeated phrases, while a linear model can still use the sparse word counts.",
    "The operational failure is priority. Only 2 of 11 Urgent complaints were labeled Urgent. Nine were called Low. With 11 Urgent rows, one or two cases swing the recall. Specific Objective 2 is the 5,430-row comparison in Table 9, the withheld-title comparison in Table 10, and the qualitative review of retrieval. Table 8 only explains why the study did not stop at the small classical pilot.",
    "The pilot is kept in the chapter because it is the reason the edge model was not treated as finished at 500 rows. A barangay reader who stops at Table 8 will think the system misses most urgent cases. That was true of the small pilot. It is a different statement from Table 9, where the same family of linear model is scored on 5,430 least-similar complaints and reaches 0.9192 macro F1 for sector. Both numbers stay in the chapter, and they are not interchangeable.",
)

PAGES[107] = html(
    "4.3 Why Table 9 is a near tie",
    "Table 9 is the Specific Objective 2 comparison on the same 5,430 least-similar sector complaints. XLM-RoBERTa reaches 92.69 percent accuracy and 0.9221 macro F1. mBERT reaches 92.56 percent and 0.9218. TF-IDF plus the linear classifier reaches 92.65 percent and 0.9192. The 0.0003 macro F1 gap between the two transformers is about 7 of 5,430 cases. No second random seed was run, so that gap is not a significant win for either model.",
    "The tie has a data reason. The synthetic complaints carry strong sector words such as drainage, sanitation, noise, and clearance. Word counts pick those up about as well as a transformer. Both fine-tuned encoders also memorized the templates: training loss fell to about 0.004969 and 0.001468 while validation loss stayed near 0.694006 and 0.707686. Per-class precision and recall were tabulated for the TF-IDF model in Table 7. They were not given a separate table for the two transformer checkpoints.",
    "Least-similar wording is not the same test as a withheld offense title. On familiar wording, a barangay terminal can run the TF-IDF edge model and a machine with a GPU can run mBERT or XLM-RoBERTa, with no practical accuracy advantage on this set. Table 10 is the comparison that changes that reading, because the offense title itself is held out.",
)

PAGES[108] = html(
    "Table 10. Sector scores when the offense title is withheld",
    "Table 10 holds out 12 offense titles, with no title shared between fit and test, and scores 480 complaints. Supports are Health and Sanitation 40, Others / General 160, Peace and Order 120, Public Infrastructure 40, and Public Safety 120. Macro F1 falls to 0.7284 for TF-IDF plus logistic regression (accuracy 0.6979), 0.7072 for mBERT (accuracy 0.7271), and 0.6818 for XLM-RoBERTa (accuracy 0.7042).",
    "Peace and Order is the collapse for the linear model: F1 0.1159 and recall 0.0667 on 120 rows, because those withheld titles do not reuse the n-grams the model memorized. mBERT Peace and Order F1 is 0.5251 and XLM-RoBERTa is 0.6137. Health and Infrastructure show a TF-IDF F1 of 1.0, but each has only 40 rows, so a perfect score there is a small sample. mBERT Health F1 is 0.6441 and Infrastructure F1 is 0.8081. XLM-RoBERTa Health F1 is 0.6265 and Infrastructure F1 is 0.6111.",
    "Table 10 does not replace Table 9. Table 9 says the three models are close when the offense has been seen. Table 10 says the linear model can fail when the title is new, especially in Peace and Order. For deployment, a barangay terminal can run the TF-IDF edge model on familiar complaints, and a machine with a GPU can run either transformer when the wording is less like the templates. Neither table is a field accuracy.",
)

PAGES[111] = ("black", html(
    "",
    "The localized ChromaDB and LlamaIndex RAG pipeline successfully grounded Llama 3 administrative recommendations in local ordinances and passed qualitative domain-expert review for linguistic and procedural validity, while formal RAGAS benchmarking, retained retrieval logs, and multi-rater validation remain necessary next steps.",
    "The green pages that follow are the added account of the recommended action. They show how one complaint is answered in Tagalog, in Bikol-Naga, and in English, and they state the limits of that reply.",
))

PAGES[112] = html(
    "Recommended action in Tagalog, Bikol-Naga, and English",
    "Specific Objective 1 does not stop at the three labels. After sector, sentiment, and priority are set, the case screen shows a recommended action beside the retrieved ordinance text. The language of that action follows the complaint. One closed-class Bikol-Naga word, such as igdi, kamo, or nin, selects Bikol-Naga even when the sentence also uses po or paki. Two or more Tagalog or Filipino markers select the Tagalog reply. Otherwise the reply is English. A code-switched complaint is answered in Tagalog unless a Bikol-Naga function word is present, in which case the reply is Bikol-Naga. If the resident has already chosen a language in the portal, that choice is kept when it does not conflict with the word check.",
    "When the complaint matches a known situation, the screen uses prepared steps for that situation in the chosen language and opens the ordinance section that belongs to the same situation. A fallen post is routed to the infrastructure section, not to a curfew provision, because the words poste, streetlight, and kuryente select the infrastructure pack before the ordinance search runs. The same four actions are written three times. Office names and form names stay in their official wording inside every reply.",
    "The next page prints those prepared steps in full. They illustrate the language routing. They are not a scored field sample, and they are not a count of how often the screen picked the right language. No reply-language match rate was stored.",
)

PAGES[113] = html(
    "Prepared steps for one fallen post, in three languages",
    "Tagalog. (1) Ipadala ang naka-duty na Tanod sa natumbang poste sa loob ng 15 minuto, at ilayo ang mga residente sa mga kawad. (2) Lagyan ng hazard cone at caution tape ang paligid ng poste at ang kalsadang katabi nito. (3) Ipasa ang natumbang poste sa Barangay Infrastructure Committee at sa CASURECO II para iangat at ayusin. (4) Itala sa blotter ang lugar, ang sira, at ang oras, tapos sabihin sa residente kapag malinis na ang daan.",
    "Bikol-Naga. (1) Ipadaara an naka-duty na Tanod sa natumbang poste sa laog nin 15 minutos, asin ilayo an mga residente sa mga kawad. (2) Lagyan nin hazard cone asin caution tape an palibot kan poste asin an kalsadang kataid kaini. (3) Ipasa an natumbang poste sa Barangay Infrastructure Committee asin sa CASURECO II tanganing iangat asin ayuson. (4) Itala sa blotter an lugar, an sira, asin an oras, tapos sabihon sa residente kun malinis na an dalan.",
    "English. (1) Send the on-duty Tanod to the fallen pole within 15 minutes and keep residents away from the wires. (2) Place hazard cones and caution tape around the fallen pole and the road beside it. (3) Endorse the fallen pole to the Barangay Infrastructure Committee and CASURECO II for lifting and repair. (4) Record the place, the damage, and the time in the barangay blotter, then tell the resident when the path is clear.",
    "What changes across the three blocks is the language of the steps. What does not change is the action: send the on-duty Tanod, keep residents away from the wires, mark the post and the road, endorse the repair, and write the blotter. The ordinance placed beside the steps is chosen from the infrastructure set for this situation. The officer can replace the recommendation. The original prediction is kept.",
)

PAGES[114] = html(
    "How a reply is produced when no prepared steps match",
    "If the complaint does not match a prepared situation, locally hosted Llama 3 drafts four numbered steps from the retrieved ordinance excerpt alone. The instruction forbids offices, penalties, and laws that are not in the excerpt. English complaints keep that draft. Filipino and Tagalog complaints send the English draft through NLLB-200, which has a Tagalog target, and the screen shows the Tagalog steps. Central Bikol is not in that NLLB-200 checkpoint, so a Bikol-Naga reply is drafted by Llama 3 directly. If that draft does not contain Bikol-Naga words, it is not shown. The same rule rejects a Filipino draft that comes back in English.",
    "The same complaint can therefore produce three different sentences and one action. The ordinance beside the steps, the sector, and the requirement that an officer can replace the recommendation stay in place. A counted reply-language audit was not kept, so no match rate is reported. The choice of language was not scored on a saved set of Bikol-Naga, Filipino, and English complaints.",
    "One official in Pili, Camarines Sur reviewed whether retrieved provisions were contextually plausible. That review is not Cohen&rsquo;s kappa, and library RAGAS scores for faithfulness, answer relevance, and context precision were not logged. The prototype still shows the reply. It does not show a percentage for the reply.",
)

PAGES[115] = ("black", html(
    "Flet-Based Administrative Dashboard and System Evaluation",
    "The integrated web-based decision support dashboard, built using Python Flet, unified the resident feedback chatbot portal (BRGYSentiSense) and the administrative control panel (Barangay Decision Support System). As demonstrated in the implemented prototype interfaces (Figures 1 and 2), the administrative dashboard rendered prototype demonstration KPI telemetry: 593 synthetic demonstration complaints, 237 Urgent or High priority cases, an average sentiment of &minus;0.42, and 93.3 percent average model confidence, with case lifecycle tracking of 514 active, 56 assigned, 4 escalated, and 19 resolved.",
    "Figures 1 and 2 in Chapter 3 are the initial design. The green pages after this one are the implemented resident portal and the list of what the working prototype adds to that design.",
))

PAGES[117] = ("image", html(
    "4.4 The implemented resident portal",
    "Specific Objective 3 is a result, so the working screen is shown here. Figure 7 is the resident portal used for the results, in the dark theme. A resident may continue as a guest or sign in, and may write in Bikol-Naga, Filipino, English, or a mix. Five sector chips are a hint. Free text is also accepted. On submit, the case receives a Case ID and a private tracking PIN. The side panel shows sector, sentiment, language, and confidence.",
    "Marked names, phone numbers, and addresses are scrubbed before the complaint is stored. A bare name with no marker is not claimed to be removed. The screen the resident sees is the one in Figure 7, not the initial sketch in Figure 1.",
))

PAGES[118] = html(
    "What the implemented prototype adds",
    "Chapter 3 shows the initial design. The working prototype adds the following, and these are the pieces a reader should look for on the screen. The resident can enter as a guest, pick a sector chip, and type in Bikol-Naga, Filipino, English, or a mix. The case comes back with a Case ID and a private PIN. The side panel shows the predicted sector, the sentiment, the language, and the confidence. Dark mode covers the login, the resident portal, the recommended-action card, and the validation notes.",
    "On the official side, the case review shows the complaint, the predicted sector, sentiment, and priority, and the recommended action in the complaint&rsquo;s language with the retrieved ordinance text beside it. For the fallen post, that action is the Tagalog, Bikol-Naga, or English steps on the preceding pages. An override asks for a reason. The original prediction and the officer&rsquo;s label are both kept. The validation panel is a 1-to-5 rubric. It does not display a kappa or a RAGAS percentage, because those scores were not produced.",
    "On a phone the queue becomes a list of cards, and the navigation scrolls sideways instead of wrapping into a tall menu. The cards that report 593 complaints, 237 urgent or high, average sentiment &minus;0.42, and 93.3 percent confidence, with 514 active, 56 assigned, 4 escalated, and 19 resolved, are demonstration telemetry from the prototype database. They are not a count of a live barangay and they are not a new accuracy. No System Usability Scale was collected, and no timed study measured a shorter resolution time.",
    "The administrative Case Review photograph, with the AI recommendation, the ordinance text, and the override reason in one frame, is not included in this copy. Figure 7 is the resident side of the same build. Figures 1 and 2 remain the initial design.",
)

PAGES[123] = html(
    "4.5 How the three objectives sit together",
    "Specific Objective 1 is the pipeline: sector, sentiment, and priority, then a case-level recommendation. Table 7 and Figures 4, 5, and 6 are the edge-model scores. The recommendation is the green section above. It answers in Tagalog, Bikol-Naga, or English, it was reviewed by one official, and it was not given a library RAGAS score.",
    "Specific Objective 2 is the comparison of mBERT, XLM-RoBERTa, and the TF-IDF linear baseline on Bikol-Naga, Filipino, and English text, using accuracy and macro precision, recall, and F1, plus a qualitative look at retrieval. Table 9 is the least-similar wording comparison. Table 10 is the withheld-title comparison. The two stay apart. The missing kappa and the missing RAGAS scores are the retrieval half of the same objective.",
    "Specific Objective 3 is the Flet dashboard that shows the legal context, the queues, the sentiment trend, and the officer&rsquo;s correction. Figure 7 is the resident side of that objective. The numbers on the cards remain demonstration telemetry. Chapter 5 can treat the system as a working decision-support prototype with those limits still in force.",
)

PAGES[126] = html(
    "Withheld titles, sentiment skew, and the reply language",
    "The findings above should be read with three limits that the headline percentages do not show. First, Table 9 is a near tie on familiar offense wording. Table 10, where 12 offense titles are withheld, is the result that belongs beside it: macro F1 falls to 0.7284, 0.7072, and 0.6818, and the linear model&rsquo;s Peace and Order F1 falls to 0.1159. Second, the 99.93 percent sentiment accuracy is only a small step above always answering Negative, which already scores 0.9877 accuracy and 0.3313 macro F1. Third, the recommended action follows the complaint&rsquo;s language in Tagalog, Bikol-Naga, or English, but no counted match rate was stored.",
    "These three limits are part of the finding, not a footnote to be dropped when the percentages are copied into a slide. The prototype finding is separate and smaller: the resident portal in Figure 7 and the official override are present, and the card totals are demonstration telemetry.",
)

PAGES[128] = html(
    "What the scores do and do not conclude",
    "The three objectives are met as a working prototype. The system can sort a code-switched complaint into sector, sentiment, and priority, then place a retrieved ordinance beside steps written in the complaint&rsquo;s language. It cannot be left to file the case alone. The 399 sector errors and the priority mistakes that stay on a neighboring tier are why the officer&rsquo;s override is part of the result.",
    "There is no practical winner among mBERT, XLM-RoBERTa, and the TF-IDF edge model on familiar wording. A barangay terminal can run the edge model. A machine with a GPU can run either transformer when the wording is less like the templates. The sentiment conclusion has to carry the class counts: 5,364 of 5,430 complaints are Negative. The dashboard conclusion is that the interface asked for by Specific Objective 3 is present, including the three-language recommendation, and that the card totals are demonstration telemetry rather than an impact evaluation.",
)

PAGES[131] = html(
    "What should be measured next",
    "The next sector test should use complaints whose offense title was not in training, with enough rows in Peace and Order, Public Infrastructure, and Public Safety to see whether the overlap in Figure 4 survives outside the templates. The 40-row perfect scores in Table 10 should not be used as a deployment claim. Sentiment should be reported with the class counts beside the accuracy, and a future set needs more Neutral and Positive complaints before the macro F1 is treated as balanced three-class skill.",
    "Priority labels should be assigned by officers on real complaints before the 96.63 percent is treated as triage judgment. Retrieved ordinance passages and the Llama 3 reply should be saved case by case, in the language the screen actually showed, before any RAGAS percentage or reply-language match rate is printed. One reviewer can check whether a reply is plausible. One reviewer cannot produce Cohen&rsquo;s kappa. A pilot can use the override log already stored by the dashboard, keep both labels, and avoid treating the demonstration card totals as the barangay&rsquo;s caseload.",
)


def main():
    doc = pymupdf.open(SRC)
    header = pymupdf.open()
    header.insert_pdf(doc, from_page=89, to_page=89)
    for index, story in PAGES.items():
        black = False
        image = False
        if isinstance(story, tuple):
            kind, story = story
            black = kind == "black"
            image = kind == "image"
        page = doc[index]
        number = header_num(page)
        clear(page)
        stamp(page, header, number)
        scale = write_body(page, story, black=black, image=image)
        print(f"page {index+1} no.{number} scale {scale:.2f} {'black' if black else 'green'}")
    tmp = ROOT / "manuscript_figures" / "_green.pdf"
    doc.save(tmp, garbage=4, deflate=True, use_objstms=0)
    shutil.copy(tmp, SRC)
    shutil.copy(tmp, ROOT / "FOD manuscript.pdf")
    print("saved", SRC)


if __name__ == "__main__":
    main()
