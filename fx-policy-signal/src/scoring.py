"""Score every statement from dovish (-1) to hawkish (+1) with two methods.

1. FOMC-RoBERTa (main method): transformer fine-tuned on hawkish/dovish FOMC sentences
   (Shah, Paturi & Chava 2023, "Trillion Dollar Words"). Labels each sentence.
2. Dictionary baseline (classical alternative): counts hawkish/dovish word combinations in
   each sentence, in the spirit of Apel & Blix Grimaldi (2012). Used to test whether the
   transformer adds value over a simple, transparent method.

Statement score = (hawkish - dovish sentences or hits) / total.
"""
import re

import numpy as np
import pandas as pd

from src import config

# paragraphs that are not about policy: vote lists, speaker names, greetings, Q&A housekeeping
SKIP = re.compile(
    r"^(Voting (for|against)|.*voted against|.*approved the following statement"
    r"|.*President of the ECB|Frankfurt am Main|Jump to the transcript"
    r"|Good afternoon|.*(take your questions|disposal for questions))", re.I)


def split_sentences(text: str) -> list[str]:
    sentences = []
    for para in text.split("\n"):
        para = para.strip()
        if not para or SKIP.match(para):
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", para):
            if len(s.split()) >= 5:
                sentences.append(s.strip())
    return sentences


def load_statements() -> pd.DataFrame:
    idx = pd.read_csv(config.STATEMENTS_FILE, keep_default_na=False)
    idx["sentences"] = idx["text"].map(split_sentences)
    return idx


# ------------------------------------------------------------------ transformer
def score_roberta(st: pd.DataFrame) -> pd.DataFrame:
    import torch
    from transformers import pipeline

    torch.manual_seed(config.SEED)
    labels_map = {"LABEL_0": "dovish", "LABEL_1": "hawkish", "LABEL_2": "neutral"}
    device = 0 if torch.cuda.is_available() else -1
    clf = pipeline("text-classification", model=config.ROBERTA_MODEL, top_k=None,
                   truncation=True, max_length=256, device=device)
    rows = []
    for r in st.itertuples():
        labels = []
        for res in clf(r.sentences, batch_size=16):
            p = {labels_map[x["label"]]: x["score"] for x in res}
            labels.append(max(p, key=p.get))
        n, h, d = len(labels), labels.count("hawkish"), labels.count("dovish")
        rows.append({"bank": r.bank, "date": r.date, "n_sentences": n, "n_hawkish": h,
                     "n_dovish": d, "n_neutral": n - h - d, "score": round((h - d) / n, 4)})
        print(f"  roberta {r.bank} {r.date}: {(h - d) / n:+.2f}")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ dictionary baseline
# Topic words where "more" is hawkish (pressure on prices / a hot economy) ...
UP_IS_HAWKISH = r"(inflation|prices?|wages?|growth|activity|demand|spending|employment|labou?r market|economy)"
# ... and where "more" is dovish (economic slack)
UP_IS_DOVISH = r"(unemployment|slack)"
UP = r"(high|higher|rise|rises|rising|rose|increase[sd]?|increasing|strong|stronger|solid|robust|elevated|accelerat\w*|pick(ed)? up|upside|tight|firm)"
DOWN = r"(low|lower|fall|falls|falling|fell|decrease[sd]?|declin\w*|weak|weaker|subdued|moderat\w*|slow\w*|soft\w*|eas(e|ed|ing)|downside|muted)"
POLICY_HAWK = r"(rais\w+|increas\w+|hik\w+|tighten\w*|restrictive|reduc\w+ (its|our) (holdings|balance sheet))"
POLICY_DOVE = r"(lower\w*|cut\w*|reduc\w+ (the )?(key|interest|policy)|accommodat\w+|asset purchases|stimul\w+|support (the|economic) )"
WINDOW = 6   # words between topic word and direction word


def _near(sentence: str, a: str, b: str) -> int:
    pat = rf"\b{a}\b(?:\W+\w+){{0,{WINDOW}}}?\W+{b}\b|\b{b}\b(?:\W+\w+){{0,{WINDOW}}}?\W+{a}\b"
    return len(re.findall(pat, sentence, flags=re.I))


def dictionary_sentence(s: str) -> int:
    hawk = _near(s, UP_IS_HAWKISH, UP) + _near(s, UP_IS_DOVISH, DOWN) + _near(s, r"(rates?|interest)", POLICY_HAWK)
    dove = _near(s, UP_IS_HAWKISH, DOWN) + _near(s, UP_IS_DOVISH, UP) + _near(s, r"(rates?|interest|policy)", POLICY_DOVE)
    return int(np.sign(hawk - dove))


def score_dictionary(st: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in st.itertuples():
        lab = [dictionary_sentence(s) for s in r.sentences]
        n, h, d = len(lab), lab.count(1), lab.count(-1)
        rows.append({"bank": r.bank, "date": r.date, "n_sentences": n, "n_hawkish": h, "n_dovish": d,
                     "n_neutral": n - h - d, "score": round((h - d) / n, 4)})
    return pd.DataFrame(rows)


def run(rescore_roberta: bool = True) -> None:
    st = load_statements()
    out = config.PROCESSED / "scores_roberta.csv"
    if rescore_roberta or not out.exists():
        score_roberta(st).to_csv(out, index=False)
    else:
        print("  using cached", out.name)
    score_dictionary(st).to_csv(config.PROCESSED / "scores_dictionary.csv", index=False)
