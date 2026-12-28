# Pakistani SMS Spam Detection — Python Backend Lab

A classroom-friendly text-classification project based on the **Text Classification (Spam Checker)** lecture. It compares three models on Pakistani SMS messages:

| Model | Features | Output |
|---|---|---|
| Multinomial Naive Bayes | Bag of Words (raw word counts) | probability |
| Logistic Regression | TF-IDF | probability |
| Linear SVM (`LinearSVC`) | TF-IDF | decision score + **calibrated** confidence |

The datasets are now separate CSV files, each algorithm has its **own Python file**, and a small **Flask** app serves the dashboard on a local URL.

> The older single-file JavaScript/HTML version remains at `../index.html` in the repository and is also served at `/offline-lab` by this Flask app. It is a separate implementation with its own seed/split, so its numbers will not match this Python 60/20/20 evaluation.

---

## 1. Quick start (Windows)

> **PDF guide:** [How to Clone and Run Locally](docs/How_to_Clone_and_Run_Locally.pdf) — step-by-step setup for a fresh PC (prerequisites, clone, virtual environment, dependencies, evaluation, server and troubleshooting).
>
> **Class quiz:** [Confusion Matrix Quiz](docs/Confusion_Matrix_Quiz.pdf) (1 page, 20 marks) · [Answer Key](docs/Confusion_Matrix_Quiz_Answer_Key.pdf) (teacher copy)

Requires **Python 3.10+**. The project folder already contains a working `.venv` in this workspace. From PowerShell:

```powershell
cd D:\github\nlp_code\spam_checker
.\.venv\Scripts\python.exe evaluate_models.py   # train + evaluate + save outputs
.\.venv\Scripts\python.exe run_server.py        # start the URL and open the browser
```

Open **http://127.0.0.1:5000/**.

Or simply double-click **`start_windows.bat`** in Explorer. It starts the Flask server and `run_server.py` opens the browser automatically.

### Separate URL files

- **`OPEN_DASHBOARD.url`** — clickable Windows Internet Shortcut for `http://127.0.0.1:5000/` (start the server first).
- **`DASHBOARD_URL.txt`** — the URL and a short note for sharing/printing.
- **`http://127.0.0.1:5000/offline-lab`** — also serves the earlier single-file JavaScript page from `../index.html`, if that file is present.

### Fresh setup on another computer

```powershell
cd D:\github\nlp_code\spam_checker
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe evaluate_models.py
.\.venv\Scripts\python.exe run_server.py
```

If `python` is not on PATH, use `py -3` or the full path to `python.exe`, for example:

```powershell
& "C:\Users\<you>\AppData\Local\Programs\Python\Python312\python.exe" -m venv .venv
```

You can also double-click **`setup_windows.bat`** for a guided first-time setup.

---

## 2. Project structure

```text
spam_checker/
├── data/
│   ├── sms_labeled_100.csv          # 100 rows: message,label  (50 spam / 50 not spam)
│   ├── sms_unlabeled_50.csv         # 50 rows: message only (prediction only)
│   └── sms_supplementary_test_labeled.csv  # 2 extra labeled challenge rows (evaluation only)
├── classifiers/
│   ├── __init__.py                  # MODEL_REGISTRY
│   ├── base.py                      # shared train_model(), predict(), save/load
│   ├── naive_bayes_classifier.py    # MODEL 1: CountVectorizer + MultinomialNB
│   ├── logistic_regression_classifier.py  # MODEL 2: TfidfVectorizer + LogisticRegression
│   └── linear_svm_classifier.py     # MODEL 3: TfidfVectorizer + calibrated LinearSVC
├── spam_app/
│   ├── service.py                   # loads models and calls predictors
│   └── api.py                       # Flask routes and /api/predict
├── web/
│   ├── index.html                   # dashboard page served by Flask
│   ├── styles.css
│   ├── app.js                       # browser rendering only (no ML logic)
│   └── favicon.svg
├── data_loader.py                   # CSV loading, validation, 60/20/20 split
├── preprocessing.py                 # lowercase + punctuation split + 2+ char tokens; keeps repeats
├── explainer.py                     # actual likelihoods / weights / bias / six-step workflow
├── evaluate_models.py               # 5-fold CV, test metrics, save models + CSVs
├── run_server.py                    # starts Flask and opens the URL
├── config.py                        # paths, seed, constants
├── requirements.txt
├── OPEN_DASHBOARD.url               # URL shortcut
├── DASHBOARD_URL.txt                # URL as plain text
├── setup_windows.bat
├── start_windows.bat
├── models/                          # generated .joblib pipelines + metadata.json
└── outputs/                         # evaluation, NB metric/confusion/prediction records, unlabelled predictions
```

`models/` and `outputs/` are created by `evaluate_models.py`.

---

## 3. Datasets

### `data/sms_labeled_100.csv`

- Exactly **100** messages.
- Exactly **50 `spam`** and **50 `not spam`**.
- Pakistani context: English, Roman Urdu, Urdu script and Pakistani English.
- Includes deliberately tricky examples such as genuine OTP alerts, genuine bank transactions, and friends discussing lotteries/scams.

```csv
message,label
"Congratulations! You have won Rs. 50,000 in the JazzCash Lucky Draw...","spam"
"Assalam o Alaikum Ammi, main 9 baje ghar aaunga...","not spam"
```

### `data/sms_unlabeled_50.csv`

- Exactly **50** messages.
- Only the `message` column exists — there is no label column.
- This file is **never** used for vocabulary, IDF, training, calibration, validation or test metrics.
- `evaluate_models.py` writes the three models' predictions to `outputs/unlabeled_predictions.csv`.

### `data/sms_supplementary_test_labeled.csv`

- **2 extra labeled challenge spam messages**, added only to the evaluation set so the dashboard includes real False Negatives for error analysis.
- They are **never** used for training, validation, CV, vocabulary, IDF or probability calibration, and they are **not** taken from the unlabeled dataset.
- The original 100-message dataset and the 60/20/20 split are unchanged. Evaluation records = 20 original test rows + 2 supplementary labeled rows = **22**.
- `data_loader.py` validates labels, duplicates and overlap with the labeled and unlabeled datasets.

`data_loader.py` checks:
- exact row counts;
- valid lowercase labels;
- 50/50 class balance;
- duplicate messages;
- no overlap between the two files;
- unlabelled file has no `label` column;
- supplementary labeled evaluation rows have valid labels and no overlap with labeled/unlabeled data.

---

## 4. The exact workflow (honest evaluation)

1. **Validate data** — `data_loader.py`.
2. **Stratified 60 / 20 / 20 split**, `random_state=42`:
   - train: 60 messages (30 spam + 30 not spam)
   - validation: 20 messages (10 + 10)
   - test: 20 messages (10 + 10)
3. For each classifier:
   - fit on **train (60)**;
   - compute training accuracy and validation accuracy;
   - run **5-fold stratified cross-validation** on the 80 train+validation messages (the vectorizer is fitted inside every fold through the pipeline);
   - refit the final model on the 80 train+validation messages;
   - evaluate once on the untouched **test (20)** split plus the **2 supplementary labeled challenge rows** (22 evaluation records total);
   - save the fitted pipeline with `joblib`.
4. Save metrics, CSV reports and unlabelled predictions.

### Why there is no leakage

Every model is a scikit-learn `Pipeline`:

```text
message -> vectorizer -> classifier
```

The vectorizer is **inside** the pipeline. It is fitted only on the rows passed to that fit (a training split or a CV fold). The original test set and the supplementary labeled challenge rows are never used to build the vocabulary, compute IDF values, fit calibration, or choose features. The `min_df=2` pruning rule is also learned from each training fold only.

`min_df=2` means a word must occur in at least two training messages to enter the vocabulary. With only 60 training rows this prevents hundreds of one-off names/typos from becoming noisy features. This was chosen from validation/CV experiments, not by tuning on the test set.

---

## 5. Where each rule lives

| Teaching rule | File | What to show students |
|---|---|---|
| Load and validate the two CSV files | `data_loader.py` | `load_labeled_data()`, `load_unlabeled_data()`, `DataValidationError` |
| Stratified 60/20/20 split | `data_loader.py` | `split_labeled_data()`, `random_state=42`, `stratify=...` |
| Lowercase, strip punctuation, drop single-letter tokens, keep repeats | `preprocessing.py` | `TOKEN_PATTERN`, `tokenize_text()`; no stopword removal and no deduplication |
| Bag of Words + Multinomial Naive Bayes | `classifiers/naive_bayes_classifier.py` | CountVectorizer, Laplace smoothing, log likelihoods |
| TF-IDF + Logistic Regression | `classifiers/logistic_regression_classifier.py` | TfidfVectorizer, weights, bias, sigmoid |
| TF-IDF + calibrated Linear SVM | `classifiers/linear_svm_classifier.py` | LinearSVC hinge loss, L2 margin, `CalibratedClassifierCV` |
| Consistent model API | `classifiers/base.py` | `train_model()`, `predict()` -> label + confidence % |
| Actual per-prediction maths | `explainer.py` | token counts/likelihoods for NB; weights/bias/push for LR and SVM |
| Train, 5-fold CV, test, save results | `evaluate_models.py` | `cross_val_score`, `StratifiedKFold`, metrics, joblib files |
| Flask JSON API | `spam_app/api.py` + `spam_app/service.py` | `/api/predict`, `/api/evaluation` |
| Browser dashboard | `web/index.html`, `web/app.js` | only fetches the API and renders JSON |

### Shared model interface

Every classifier in `classifiers/` supports the same calls:

```python
from classifiers import MODEL_REGISTRY
from config import MODEL_FILES

model = MODEL_REGISTRY["logistic_regression"]()
model.train_model(train_texts, train_labels)

prediction = model.predict(["Is lunch free today?"])[0]
# {
#   "label": "not spam",
#   "confidence": 52.89,
#   "probabilities": {"not spam": 0.5289, "spam": 0.4711}
# }

trace = model.explain("Is lunch free today?")
print(trace["calculation"])
```

`predict()` always returns `label` and `confidence` as a percentage. `explain()` returns the real calculation trace used by the web dashboard.

---

## 6. Formulas and what the explanation shows

### Naive Bayes

```text
P(w | c) = (count(w, c) + alpha) / (totalWords(c) + alpha * |V|)
score(c)  = log P(c) + sum count(w) * log P(w | c)
```

The explanation reads `feature_count_`, `feature_log_prob_` and `class_log_prior_` from the fitted `MultinomialNB`. It shows the actual vocabulary size, word counts, smoothed probabilities, class priors, log scores and stable softmax posterior.

### Logistic Regression

```text
z = w · x + b
p(spam | x) = 1 / (1 + e^(-z))
```

The explanation reads the fitted `coef_` and `intercept_`, multiplies each active TF-IDF value by its weight, sums the pushes plus bias, applies the sigmoid and lists the top evidence for both classes.

### Linear SVM

```text
f(x) = w · x + b
hinge loss = max(0, 1 - y * f(x))
objective = 0.5 * ||w||² + C * sum(hinge losses)
```

`LinearSVC(loss="hinge")` learns a maximum-margin linear boundary. Its raw output is a distance, not a probability. The pipeline wraps it in `CalibratedClassifierCV(method="sigmoid", ensemble=False)` so the dashboard can show a calibrated confidence percentage. The final label is chosen from the calibrated probabilities; if the sigmoid calibration shifts the 0.5 threshold, the raw `f(x) > 0` side can differ and the workflow adds an explicit note. The explanation shows the raw `f(x)`, L2 penalty term, geometric margin, hinge loss and calibrated probabilities.

> scikit-learn 1.10 renamed the explicit Logistic Regression regularisation `C` to `alpha` (`alpha = 1/C`). The model file detects which parameter the installed version exposes, so it works on older and newer scikit-learn.

---

## 7. Evaluation output

Running:

```powershell
.\.venv\Scripts\python.exe evaluate_models.py
```

prints the dataset summary, training/validation/CV/test accuracy for every model, confusion matrices, precision/recall/F1, error counts and error rates, unlabelled prediction totals, and writes:

| File | Contents |
|---|---|
| `models/naive_bayes.joblib` | fitted BoW + MultinomialNB pipeline |
| `models/logistic_regression.joblib` | fitted TF-IDF + LogisticRegression pipeline |
| `models/linear_svm.joblib` | fitted TF-IDF + calibrated LinearSVC pipeline |
| `models/metadata.json` | metrics + hyperparameters + dedicated Naive Bayes evaluation record + all 22 labeled test prediction records + complete TF-IDF vocabulary record |
| `outputs/model_comparison.csv` | one row per model with accuracy, precision, recall, F1, errors and error rate |
| `outputs/tfidf_vocabulary.csv` | complete fitted `TfidfVectorizer` vocabulary: feature index, term, IDF value and both linear model weights |
| `outputs/evaluation_results.json` | full evaluation metadata (including the NB dashboard record and TF-IDF vocabulary) |
| `outputs/naive_bayes_evaluation.json` | dedicated Naive Bayes evaluation record: metrics, percentages, formulas, confusion matrix and per-message predictions |
| `outputs/naive_bayes_confusion_matrix.csv` | actual-vs-predicted Naive Bayes confusion matrix |
| `outputs/naive_bayes_test_predictions.csv` | all 22 labeled evaluation records with actual label, predicted label, confidence, correctness, `error_type`, `marked_incorrect`, `confusion_cell` and `record_source` |
| `outputs/naive_bayes_misclassified_messages.csv` | only the 6 incorrect Naive Bayes predictions, marked `INCORRECT`, with actual/predicted labels, error type, cell, source and confidence |
| `outputs/unlabeled_predictions.csv` | 50 prediction-only messages + all three model outputs (no ground-truth labels) |

Results on the current evaluation records with `random_state=42` (actual output, not hand-written). Test metrics use 22 labeled evaluation records: 20 original held-out test rows + 2 supplementary labeled challenge rows.

| Model | Train | Validation | 5-fold CV | Test | Precision | Recall | F1 | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Bayes | 96.67% | 80.00% | 82.50% ± 10.75% | 72.73% | 71.43% | 83.33% | 76.92% | 6 |
| Logistic Regression | 96.67% | 85.00% | 85.00% ± 12.25% | 72.73% | 75.00% | 75.00% | 75.00% | 6 |
| Linear SVM | 100.00% | 95.00% | 88.75% ± 7.29% | 81.82% | 90.00% | 75.00% | 81.82% | 4 |

### TfidfVectorizer complete vocabulary vector

The page includes a dedicated **TfidfVectorizer — complete vocabulary vector** card (also linked as **TF-IDF vocab** in the top navigation). It is populated from the fitted pipelines, not typed into the HTML:

- All **187** vocabulary terms in feature-index order (`index 0 … 186`), with the aligned fitted `idf_` value.
- Learned linear weights `w_j` for both **Logistic Regression** and **Linear SVM**; positive weights push toward spam and negative weights push toward not spam.
- Vectorizer parameters: `token_pattern=(?u)\b\w\w+\b`, `ngram_range=(1, 1)`, `min_df=2`, `norm='l2'`, `use_idf=True`, `smooth_idf=True`, `sublinear_tf=False`, `lowercase=True`.
- A live search box filters terms without removing them from the downloaded record; clearing shows all 187 rows again.
- An expandable **raw fitted vectors** panel shows the complete `vocabulary_` dictionary (`term → index`) and the complete `idf_` array rendered directly from the Python record.
- Download link: `/download/tfidf-vocabulary` (`outputs/tfidf_vocabulary.csv`).

Both TF-IDF pipelines are fitted only on the 80 train + validation rows; test, supplementary challenge and unlabeled rows never affect the vocabulary or IDF values.

### Current-message TF-IDF vector and x/y plot

The **Current message — TF-IDF vector plot** card in the Playground section shows the exact fitted `TfidfVectorizer` vector for whatever text is currently in the message box. It updates automatically after typing/sample selection (debounced `POST /api/tfidf-vector`) and immediately from the `tfidf_message_vector` field returned by `POST /api/predict`:

- **X-axis:** vocabulary feature index `j` (`0 … 186`).
- **Y-axis:** L2-normalised TF-IDF value `x_j`.
- Non-zero coordinates are drawn as blue stems/points with term labels; zero coordinates are shown as grey dots on the x-axis.
- Metadata shows vector shape (`1 × 187`), non-zero/zero counts, L2 norm and axis labels.
- Expandable details list every non-zero coordinate (index, term, IDF, TF-IDF value, Logistic Regression weight, Linear SVM weight) and the complete 187-value dense vector including zeros.

The browser only draws the SVG from Python-returned coordinates; all vector values come from the fitted pipeline.

### Naive Bayes evaluation metrics dashboard

The existing webpage now shows a dedicated **Model Evaluation Metrics** dashboard for Naive Bayes. It is generated from the actual predictions on 22 labeled evaluation records (20 original held-out test rows + 2 supplementary labeled challenge spam messages):

- Accuracy = `(TP + TN) / Total Predictions`
- Precision = `TP / (TP + FP)`
- Recall = `TP / (TP + FN)`
- F1-score = `2 × (Precision × Recall) / (Precision + Recall)`
- Errors = `FP + FN`, with error rate = `(Errors / Total Predictions) × 100`

Naive Bayes actual evaluation values: **Accuracy 72.73% (16/22), Precision 71.43%, Recall 83.33%, F1-score 76.92%, Errors 6 (27.27% error rate), TP 10, TN 6, FP 4, FN 2.** Counts: actual Spam 12, actual Not Spam 10, predicted Spam 14, predicted Not Spam 8. Scikit-learn functions compute accuracy, precision, recall, F1 and the confusion matrix; `zero_division=0` and explicit empty-set/total guards keep every division safe. Only labeled evaluation records are used; the 50 unlabeled messages are never scored for these metrics.

The dashboard lists all 22 labeled evaluation messages with filters for **All / TP / FN / FP / TN / Incorrect only**, so users can see exactly which message belongs to each confusion-matrix cell. Incorrect predictions are marked `INCORRECT` with error type, cell and confidence. The two supplementary challenge records are tagged `supplementary challenge` in the table. They are evaluated only and never used for training, CV, vocabulary, IDF or calibration.

Current incorrect NB messages (6 total: 4 False Positives + 2 False Negatives):

| Cell | Message | Actual | Predicted | Confidence |
|---|---|---|---|---:|
| FP | Nadia, your CNIC will be delivered to your home in 7 working days. Track your application online. | Not Spam | Spam | 93.28% |
| FP | Dear customer, your account statement for November is available in the app. | Not Spam | Spam | 72.83% |
| FP | JazzCash: You have received Rs. 5,000 from Ahmed. Your new balance is Rs. 8,250. | Not Spam | Spam | 92.10% |
| FP | Your appointment with Dr. Sara is confirmed for 5pm today. Reply OK to confirm. | Not Spam | Spam | 90.12% |
| FN | Dear candidate, your application for the accountant position has been shortlisted. Kindly deposit the document verification charges at our office to confirm your interview. | Spam | Not Spam | 55.04% |
| FN | Mubarak ho, aap ko office assistant ki job offer hui hai. Joining se pehle office mein fee jama karwayein. | Spam | Not Spam | 99.16% |

The page also shows a separate **Educational example only — not actual model results** card with the worked 100-email example (TP 40, TN 45, FP 5, FN 10 → Accuracy 85%, Precision 88.89%, Recall 80%, F1 84.21%, Errors 15). The amber dashed card is clearly distinct from the actual model dashboard.

Any result changes if you edit the CSV files or labeled test predictions. Re-run `evaluate_models.py`; the running Flask service detects the changed saved records automatically. The dashboard's **Refresh evaluation** button also requests a fresh reload from Python.

---

## 8. Running the web app

```powershell
.\.venv\Scripts\python.exe run_server.py
```

Open **http://127.0.0.1:5000/**.

Features:

- A **Model Evaluation Metrics** dashboard with five actual Naive Bayes metric tiles (Accuracy, Precision, Recall, F1-score, Errors), a color-coded confusion matrix (TP/TN/FP/FN with actual/predicted Spam and Not Spam labels), a definition table, and a separate educational worked example.
- A **Test messages behind each confusion-matrix cell** table with filters for All / TP / FN / FP / TN / Incorrect only, actual and predicted labels, cell badge, `INCORRECT`/`CORRECT` status, error type and confidence.
- A **TfidfVectorizer — complete vocabulary vector** card showing all 187 terms, feature indices, fitted IDF values, Logistic Regression and Linear SVM weights, searchable rows, expandable raw `vocabulary_`/`idf_` vectors and a CSV download.
- A **Current message — TF-IDF vector plot** card showing the live 187-value vector for the current input with labeled x-axis (vocabulary feature index) and y-axis (L2-normalised TF-IDF value), active-term table, complete dense vector and expandable details.
- **Refresh evaluation** button plus downloadable evaluation JSON, confusion matrix CSV, all-test-prediction CSV, incorrect-only CSV and TF-IDF vocabulary CSV.
- Three model checkboxes — select one for a focused explanation, or keep all three to compare.
- Classroom sample buttons: obvious spam, normal chat, the tricky “Is lunch free today?”, polite spam, and Urdu script.
- Label + confidence percentage + spam/not-spam probability bars for every selected model.
- A full-width **Detailed Python workflow** panel below the result cards, with a tab for each selected model and the complete six-step trace:
  1. Clean, normalize and tokenize — shows original text, lowercasing, removed punctuation/symbols, dropped single-letter tokens (e.g. `a`), final tokens, repeated tokens kept with multiplicity (e.g. `you` ×3) and that no stopword removal is applied
  2. Corpus priors / TF-IDF training space
  3. Keep known words (and list unknown words)
  4. Word probabilities with Laplace smoothing / learned feature weights
  5. Apply the model formula with substituted real numbers
  6. Final prediction, probabilities and winning class
- Strongest spam-side and not-spam-side evidence plus model notes below the steps.
- Evaluation table and CSV download links.
- The browser does not contain model weights or vectorizers; every prediction is a `POST /api/predict` call to Flask.

### Naive Bayes six-step trace

For Naive Bayes the panel mirrors a classroom terminal walkthrough:

```text
STEP 1: CLEAN, NORMALIZE AND TOKENIZE
Original text / Lowercased
Punctuation/symbols removed (e.g. '!' x1, ',' x1, '.' x2)
Single-letter tokens dropped (e.g. 'a' x1; 'an' is kept)
Final tokens (with repeats preserved, e.g. 'you' x3)
Repeated tokens kept and counted, not deduplicated
Stopword removal: none (stop_words=None; negation words preserved)

STEP 2: CLASS PRIORS FROM TRAINING DATA
Total training messages, P(spam), P(not spam), vocabulary size

STEP 3: KEEP WORDS THE MODEL KNOWS
Known words / Unknown words

STEP 4: WORD PROBABILITIES WITH LAPLACE SMOOTHING
word | count(spam) | P(w|spam) | count(not spam) | P(w|not spam)
+ full substituted arithmetic for every known word:
  P(w | spam)     = (count + alpha) / (558 + (alpha * 187)) = ... = 0.xxxxx
  P(w | not spam) = (count + alpha) / (338 + (alpha * 187)) = ... = 0.xxxxx

STEP 5: APPLY NAIVE BAYES FORMULA
log prior + each substituted log-likelihood term for spam and not spam

STEP 6: FINAL PREDICTION
log scores, comparison, selected class
+ two-class softmax derivation:
  M = max(log scores)
  P(spam|message) = exp(score_spam - M) / (exp(score_spam - M) + exp(score_not_spam - M))
  P(not spam|message) = exp(score_not_spam - M) / (same denominator)
```

The numbers come from the actual fitted model, not from the example text. In this project the final pipeline is fitted on **80 train + validation messages (40 spam + 40 not spam)** with a **187-word TF-IDF / BoW vocabulary** and **Laplace alpha = 0.5**. Step 4 prints the per-word arithmetic (numerator, common smoothing term, both class denominators, division and result); Step 5 uses `score(c) = log P(c) + Σ count_message(w) × log P(w | c)`. Displayed log terms are rounded for readability while final probabilities use full precision. The demo in some lecture outputs uses 101 training messages and vocabulary 638; those numbers belong to a different training set, so this dashboard correctly shows its own fitted values.

Logistic Regression and Linear SVM use the same detailed six-step presentation for TF-IDF:

1. Clean, normalize and tokenize — explicitly shows punctuation/symbol removal, single-letter token removal (`a`), repeated tokens kept (`you` ×3 → TF = 3), and no stopword removal.
2. Show `IDF(t) = log((1 + N) / (1 + DF(t))) + 1` with the actual training message count and vocabulary size.
3. List known and unknown words.
4. Show the active-feature table plus, for every known feature, the full TF-IDF derivation. This includes the substituted IDF calculation `ln((1 + N) / (1 + DF(t))) + 1` with `N = 80` and the term's actual training document frequency (e.g. `congratulations`: DF = 2 → `ln(81 / 3) + 1 = 3.29583687 + 1 = 4.29583687`), followed by `TF * IDF`, L2 normalisation, learned weight and `push = w * x`. It also shows the complete L2-norm derivation: every active coordinate squared, the sum of squared raw TF-IDF values, and `sqrt(sum)` yielding the divisor used for normalisation. A worked example directly below the summary table substitutes one row's numbers into `raw TF-IDF = TF * IDF`, `x = raw / L2_norm` and `push = w * x` before the full per-word derivations. It also explains that `w` is a training-time parameter, not computed from the current message: the workflow shows the Logistic Regression objective/gradient with the fitted gradient check for each feature (e.g. `congratulations`: DF = 2, `C * Σ(p_i - y_i)x_ij = -0.19880322`, `w_j + C*Σ = -0.00023013 ≈ 0`) or the Linear SVM hinge + L2 objective and training document counts.
5. Substitute every feature push into `z = b + Σ w·x` or `f(x) = b + Σ w·x`, then show the sigmoid calculation or the SVM L2 objective, norm, geometric margin, hinge loss and fitted sigmoid-calibration calculation.
6. Final decision, probabilities, comparisons and prediction.

The API returns this structure as `explanation.workflow` (a list of six `{step, title, body}` objects), with a plain-text copy in `explanation.workflow_text`.

Optional arguments:

```powershell
.\.venv\Scripts\python.exe run_server.py --port 5050
.\.venv\Scripts\python.exe run_server.py --no-browser
.\.venv\Scripts\python.exe run_server.py --host 0.0.0.0 --port 5000
```

`--host 0.0.0.0` lets other devices on the same local network open the dashboard using this computer's LAN IP. It is not a public internet hosting configuration.

### API quick reference

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Python-backed dashboard page |
| GET | `/offline-lab` | earlier single-file JavaScript lab (if `../index.html` exists) |
| GET | `/api/health` | server and model readiness |
| GET | `/api/models` | model descriptions + metrics |
| GET | `/api/evaluation` | complete evaluation metadata; `?refresh=1` forces a reload from saved records |
| GET | `/api/tfidf-vocabulary` | complete fitted TfidfVectorizer vocabulary, IDF vector, parameters and weights |
| POST | `/api/tfidf-vector` | `{"message": "..."}` → full 187-coordinate TF-IDF vector, active features, L2 norm and axis labels for that message |
| GET | `/api/examples` | classroom sample messages |
| GET | `/api/unlabeled` | 50 batch predictions from `outputs/` |
| POST | `/api/predict` | predict + explain selected models (returns six-step `explanation.workflow` and `tfidf_message_vector`) |
| GET | `/download/labeled` | download `sms_labeled_100.csv` |
| GET | `/download/unlabeled` | download `sms_unlabeled_50.csv` |
| GET | `/download/naive-bayes-evaluation` | download `naive_bayes_evaluation.json` |
| GET | `/download/naive-bayes-test-predictions` | download the 22-row `naive_bayes_test_predictions.csv` |
| GET | `/download/naive-bayes-confusion-matrix` | download `naive_bayes_confusion_matrix.csv` |
| GET | `/download/naive-bayes-misclassified` | download `naive_bayes_misclassified_messages.csv` |
| GET | `/download/tfidf-vocabulary` | download the complete 187-term `tfidf_vocabulary.csv` |

Example request:

```powershell
$body = @{ message = "Is lunch free today?"; models = @("naive_bayes","logistic_regression","linear_svm") } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:5000/api/predict" -ContentType "application/json" -Body $body
```

---

## 9. Suggested classroom walkthrough

1. **Open the CSVs** (`data/`) and count the rows/classes together.
2. **Run `data_loader.py`** and show the stratified split.
3. **Open `preprocessing.py`** and tokenize a few messages live.
4. **Open each classifier file separately**:
   - Naive Bayes: counting, Laplace smoothing, log scores.
   - Logistic Regression: TF-IDF, weights, bias, sigmoid.
   - Linear SVM: hinge loss, margin, why calibration is needed.
5. **Run `evaluate_models.py`** and compare train vs validation vs CV vs test.
6. **Start `run_server.py`** and test:
   - “Is lunch free today?” — NB can be fooled by the word *free*, while the linear models may disagree.
   - A polite spam message — compare which words push each model toward spam.
   - The Urdu-script sample — use the unknown-token list to discuss vocabulary coverage and why the models can disagree on low-resource Urdu text.
   - Remove all models, select only Linear SVM, and note the calibrated confidence versus the raw decision score in the explanation.
7. **Open `explainer.py`** to show that the dashboard numbers come from the fitted pipeline, not hard-coded strings.

---

## 10. Extending and troubleshooting

- **Change a model:** edit the relevant `classifiers/*.py` file, then re-run `evaluate_models.py` and restart `run_server.py` (or reload the page after re-running).
- **Change data:** edit the CSV files, then run `evaluate_models.py`. If the row counts or labels break the contract, `DataValidationError` explains exactly what is wrong.
- **Port already in use:** `run_server.py --port 5050` and open `http://127.0.0.1:5050/`.
- **Browser shows “Flask server is not reachable”:** make sure `run_server.py` is still running and open the URL shown in the terminal.
- **scikit-learn version warnings/errors:** install with `requirements.txt` in a fresh `.venv`. The Logistic Regression file already handles the `C` → `alpha` change in scikit-learn 1.10.
- **Delete generated models:** remove `models/*.joblib` and `models/metadata.json`; the next API call re-trains automatically, or run `evaluate_models.py`.

### Limitations of this teaching dataset

- Only 100 labelled messages, with 60 used for the first fit and 80 for the final fit; the original held-out test split has 20 messages (plus 2 supplementary labeled challenge rows, 22 evaluation records total), so one error still changes accuracy by several percentage points.
- Roman Urdu spelling is not standardised and Urdu-script vocabulary is sparse. `min_df=2` deliberately drops one-off words, so some Urdu tokens are unknown and are ignored at prediction time; the explanation exposes this.
- The models use word unigrams only and no stemming/lemmatisation/stopword removal (negation words are therefore preserved). Repeated words are **not deduplicated**: `You You You` becomes three `you` tokens, so Naive Bayes uses `count(you) = 3` and TF-IDF uses term frequency `3` before L2 normalisation. The tokenizer keeps word-like tokens of 2+ characters, so single-letter words such as `a` are dropped while numeric pieces such as `50` and `000` (from `50,000`) are legitimate features and appear in the Step 1 token list.
- Real inbox traffic has much greater volume, class imbalance, evolving scam templates and adversarial messages. This is a teaching lab, not a production spam filter.
- The calibrated SVM confidence is an estimate from sigmoid calibration, not a guarantee of correctness.
