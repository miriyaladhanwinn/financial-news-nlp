# Financial News NLP — Can financial text predict a label without data leakage?

**Research question:** given one sentence of financial news, can a model predict
its human-annotated sentiment label (negative / neutral / positive) — and can
that be measured honestly, without leaking information from the test set into
training?

This is portfolio project 1 of 3 from the DeepThinksFinance *Google Student
Researcher 2027 · India* application guide. It is not a Google project and
implies no placement.

## Dataset

- **Financial PhraseBank v1.0** (Malo et al., 2014, *"Good debt or bad debt:
  Detecting semantic orientations in economic texts"*, JASIST 65).
  4,846 sentences from English-language financial news, each labelled
  positive / neutral / negative by 5–8 annotators with finance backgrounds.
- **Source:** https://huggingface.co/datasets/financial_phrasebank/resolve/main/data/FinancialPhraseBank-v1.0.zip
  (681,890 bytes; `Sentences_50Agree.txt`, i.e. ≥50% annotator agreement).
- **Licence:** CC-BY-NC-SA 3.0 (see `data/FinancialPhraseBank-v1.0/License.txt`).
- **Label distribution:** neutral 2,879 (59.4%), positive 1,363 (28.1%),
  negative 604 (12.5%). Mean sentence length 23.1 words (median 21, range 2–81).

## The leakage question — answered honestly

The dataset ships **no per-example timestamps** (sentences mention years such
as 2007–2010 inside their text, but there is no date column), so a
time-aware train/test split is **impossible** here. The experiment therefore
uses a **stratified random 80/20 split** (`random_state=42`: 3,876 train /
970 test), which:

- guarantees the test set is unseen during training (no train/test overlap —
  verified by construction of the split), and
- **cannot** rule out temporal leakage: sentences from the same news period
  can land on both sides of the split, so the score is an upper bound on
  how the model would do on genuinely future news.

A time-aware split is the correct design for a dated corpus; this dataset
simply does not support one, and the results below must not be read as a
trading signal.

## Method

- **Baseline:** majority-class classifier — predicts `neutral` for every
  test sentence. This is the honest floor: with 59.4% neutral labels, doing
  nothing clever already scores ~59% accuracy.
- **Model:** TF-IDF vectoriser (word unigrams + bigrams, `min_df=2`,
  `max_features=10,000`, sublinear TF) + logistic regression
  (`C=1.0`, `max_iter=1000`, `class_weight="balanced"`, `random_state=42`).
  No FinBERT / transformer was used — deliberately, so the simple baseline
  comparison stays interpretable.
- **Metric:** macro-F1 is the headline metric (it treats the three classes
  equally, so the 59% neutral majority cannot inflate it); accuracy,
  precision and recall are reported alongside.

## Results (measured — test set, n = 970)

| Model | Accuracy | Macro precision | Macro recall | **Macro F1** | Weighted F1 |
|---|---|---|---|---|---|
| Majority-class baseline | 0.594 | 0.198 | 0.333 | **0.248** | 0.443 |
| TF-IDF + logistic regression | 0.749 | 0.696 | 0.716 | **0.705** | 0.750 |

Per-class (model):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.604 | 0.694 | 0.646 | 121 |
| neutral | 0.831 | 0.809 | 0.820 | 576 |
| positive | 0.652 | 0.645 | 0.648 | 273 |

Confusion matrix (rows = true, columns = predicted; order negative /
neutral / positive):

```
[[ 84  26  11]
 [ 27 466  83]
 [ 28  69 176]]
```

The model beats the baseline by **+0.456 macro-F1** (0.705 vs 0.248) and
+15.5 points of accuracy — but the baseline's 0.594 accuracy shows why
accuracy alone would flatter a lazy model on this imbalanced data.

## Error analysis (244 of 970 test sentences wrong — 25.2% error rate)

Most common confusions (true → predicted):

| True → predicted | Count |
|---|---|
| neutral → positive | 83 |
| positive → neutral | 69 |
| positive → negative | 28 |
| neutral → negative | 27 |
| negative → neutral | 26 |

Patterns, from the misclassified examples in `results/metrics.json`:

- **The neutral/positive boundary is the weak point.** 152 of 244 errors
  (62%) sit on it. Neutral sentences that merely report a deal, a gain or a
  figure ("Outokumpu said it has agreed to sell the Hitura nickel mine…",
  "Neste Oil extended yesterday's gains…") get called positive, while
  mildly positive statements with hedged wording ("moving into the new
  headquarters signifies the beginning of a new era") get called neutral.
  The annotators judged investor impact, not surface wording — a bag of
  words cannot see that distinction.
- **45.1% of all errors (110/244) are neutral sentences mislabelled as
  positive or negative.** Neutral is the majority class, but also the
  hardest: it is the label for "no investor-relevant sentiment", which is a
  judgement call, not a lexical property.
- **Sign flips are rare but real:** 28 positive sentences were called
  negative (e.g. "The diesel margin has remained high."), and 11 negative
  ones were called positive — short sentences with one strong word and no
  context are the usual cause.

## How to reproduce

```bash
pip install -r requirements.txt   # scikit-learn, pandas, numpy
python train.py                    # ~3 s; writes results/metrics.json,
                                   # results/classification_reports.txt,
                                   # results/run_log.txt
```

Fixed seeds (`random_state=42`) make the run deterministic. Verified
environment: Python 3.12.3, scikit-learn 1.9.1, pandas 2.1.4, numpy 1.26.4.
The dataset zip is vendored under `data/` so the run works offline after
the one-time download.

## Limitations (honest)

- **No time-aware split possible** — see "The leakage question" above. The
  0.705 macro-F1 is an in-period estimate, not a forecast of future-news
  performance.
- **8 exact-duplicate sentences** exist in the 4,846 (kept as-is; removing
  them changes nothing material, and silently dropping data would be worse
  than documenting it).
- **One dataset, one model configuration, one split.** No hyperparameter
  search, no cross-validation, no FinBERT comparison — those are the obvious
  next steps, not claims made here.
- **Class imbalance** (59% neutral) means the minority classes are learned
  from few examples; negative-class F1 of 0.646 rests on only 121 test
  sentences.
- **This is sentiment classification, not market prediction.** Nothing here
  predicts prices, and nothing in this repo should be used to trade.

## CV bullet

> Asked whether financial text can predict a sentiment label without data leakage; classified 4,846 Financial PhraseBank sentences with TF-IDF + logistic regression, beating a majority-class baseline (macro-F1 0.70 vs 0.25) on a stratified 80/20 split — and documented that no time-aware split was possible because the dataset has no timestamps.
