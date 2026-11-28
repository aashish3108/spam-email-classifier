# Spam Email Classifier

An end-to-end NLP and Machine Learning web application and analysis project that classifies email and SMS messages as **Spam** or **Not Spam** in real time using **TF-IDF** feature extraction and a calibrated **LinearSVC** classifier.

## Project Objective

Build a complete, leak-free spam detection pipeline that:
- Cleans and preprocesses raw message text (lowercasing, tokenization, alphanumeric filtering, stopword removal, and Porter stemming).
- Extracts normalized n-gram/word importance features with `TfidfVectorizer(max_features=3000)` on an 80/20 stratified train–test split.
- Benchmarks **Multinomial Naive Bayes**, **Logistic Regression**, and **LinearSVC (wrapped in `CalibratedClassifierCV`)** on Accuracy, Precision, Recall, and F1-Score.
- Serves the best-performing model via a responsive **Flask** web interface showing prediction badges, confidence bars, and top TF-IDF trigger tokens.
- Documents exploratory analysis, visualizations, and evaluation metrics inside an executed Jupyter Notebook.

---

## Folder Structure

```text
spam-classifier/
├── dataset/
│   └── spam.csv                     # Raw SMS/Email spam dataset (5,572 rows, latin-1)
├── model/
│   ├── spam_model.pkl               # Best trained model (Calibrated LinearSVC)
│   └── vectorizer.pkl               # Fitted TfidfVectorizer (max_features=3000)
├── static/
│   └── style.css                    # Responsive frontend styles
├── templates/
│   └── index.html                   # Web UI with sample autofill & fetch('/predict')
├── .gitignore                       # Ignores caches/venvs while keeping model/*.pkl
├── app.py                           # Flask backend (/ and /predict routes)
├── train_model.py                   # Data cleaning, preprocessing, training & evaluation
├── Spam_Classifier_Analysis.ipynb   # Executed 10-step analysis & visualization notebook
├── requirements.txt                 # Python dependencies
└── README.md                        # Project documentation
```

---

## Setup & Run Instructions

> **Windows Note:** On Windows PCs where bare `python` points to the Microsoft Store alias, use `py` (verified with **Python 3.15.2**) for all commands below.

### 1. Install Dependencies

```powershell
py -m pip install -r requirements.txt
```

### 2. (Optional) Re-train & Benchmark Models

Pre-trained artifacts (`model/spam_model.pkl` and `model/vectorizer.pkl`) are already included so the web app runs out of the box. To re-run training from scratch:

```powershell
py train_model.py
```

### 3. Run the Flask Web App

```powershell
py app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser, paste any message (or use **Load Sample Spam** / **Load Sample Safe Email**), and click **Analyze Email**.

### 4. (Optional) Re-execute the Analysis Notebook

```powershell
py -m jupyter nbconvert --to notebook --execute --inplace Spam_Classifier_Analysis.ipynb
```

---

## Model Evaluation Results

Evaluated on the **5,158** deduplicated messages (`4,516` Not Spam / `642` Spam) using an **80/20 stratified split** (`random_state=42`):

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| `MultinomialNB` | 0.9680 | 0.9798 | 0.7578 | 0.8546 |
| `LogisticRegression` | 0.9661 | 1.0000 | 0.7266 | 0.8416 |
| **`LinearSVC (Calibrated)`** | **0.9797** | **0.9496** | **0.8828** | **0.9150** |

---

## Key Insights

- **Class Imbalance Makes Accuracy Misleading:** With ~87.6% Not Spam and ~12.4% Spam messages, a trivial classifier predicting only Not Spam would still score ~87.6% accuracy. Precision, Recall, and F1-Score are essential to measure actual spam detection quality.
- **Why High Precision Matters:** A false positive flags a legitimate email (such as a bank alert, invoice, or job update) as spam. `LogisticRegression` achieved `1.0000` Precision (zero false positives), while `LinearSVC (Calibrated)` maintained strong Precision (`0.9496`).
- **Why `LinearSVC (Calibrated)` Was Selected:** Although `LogisticRegression` had `1.0000` Precision, its Recall was `0.7266` (missing ~27% of spam). `LinearSVC (Calibrated)` achieved the highest **F1-Score (`0.9150`)** and **Accuracy (`0.9797`)** with balanced Recall (`0.8828`), while `CalibratedClassifierCV` enables reliable confidence percentages via `predict_proba()`.
