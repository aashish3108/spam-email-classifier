"""Train and compare spam classification models and persist the best pipeline artifacts."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"

NLTK_RESOURCES = {
    "tokenizers/punkt": "punkt",
    "tokenizers/punkt_tab": "punkt_tab",
    "corpora/stopwords": "stopwords",
}

_STEMMER: PorterStemmer | None = None
_STOP_WORDS: set[str] | None = None


def ensure_nltk_data() -> None:
    """Download required NLTK tokenizers and stopwords if not already available."""
    for resource_path, package_name in NLTK_RESOURCES.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


def _get_text_processors() -> tuple[PorterStemmer, set[str]]:
    """Return cached stemmer and English stopword set, downloading NLTK data if needed."""
    global _STEMMER, _STOP_WORDS
    if _STEMMER is None or _STOP_WORDS is None:
        ensure_nltk_data()
        _STEMMER = PorterStemmer()
        _STOP_WORDS = set(stopwords.words("english"))
    return _STEMMER, _STOP_WORDS


def transform_text(text: str) -> str:
    """Lowercase, tokenize, remove non-alphanumeric tokens and stopwords, and stem text."""
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)

    stemmer, stop_words = _get_text_processors()
    tokens = word_tokenize(text.lower())
    processed = [
        stemmer.stem(token)
        for token in tokens
        if token.isalnum() and token not in stop_words
    ]
    return " ".join(processed)


def _resolve_dataset_path(dataset_dir: Path) -> Path:
    """Locate the dataset CSV file inside dataset_dir."""
    default_csv = dataset_dir / "spam.csv"
    if default_csv.is_file():
        return default_csv

    csv_files = sorted(dataset_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV file found in {dataset_dir}")
    return csv_files[0]


def _read_csv_with_fallback(csv_path: Path) -> pd.DataFrame:
    """Read a CSV file trying UTF-8 first and falling back to Latin-1."""
    for encoding in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(csv_path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError(
        "utf-8/latin-1", b"", 0, 1, f"Unable to decode {csv_path} as utf-8 or latin-1"
    )


def load_dataset(dataset_dir: Path = DATASET_DIR) -> pd.DataFrame:
    """Load, clean, rename, encode labels, and deduplicate the spam dataset."""
    csv_path = _resolve_dataset_path(dataset_dir)
    df = _read_csv_with_fallback(csv_path)

    # Drop unnamed columns (e.g. Unnamed: 2..4), blank headers, and all-empty columns.
    col_names = df.columns.astype(str).str.strip()
    keep_mask = (~col_names.str.lower().str.startswith("unnamed")) & (col_names != "")
    df = df.loc[:, keep_mask].copy()
    df.columns = df.columns.astype(str).str.strip()
    df = df.dropna(axis=1, how="all")

    rename_map = {}
    if "v1" in df.columns and "label" not in df.columns:
        rename_map["v1"] = "label"
    if "v2" in df.columns and "text" not in df.columns:
        rename_map["v2"] = "text"
    df = df.rename(columns=rename_map)

    if "label" not in df.columns or "text" not in df.columns:
        raise ValueError(
            f"Expected 'label'/'text' (or 'v1'/'v2') columns, got: {list(df.columns)}"
        )

    df = df[["label", "text"]].dropna(subset=["label", "text"]).copy()
    df["label"] = (
        df["label"].astype(str).str.strip().str.lower().map({"ham": 0, "spam": 1})
    )
    df["text"] = df["text"].astype(str).str.strip()
    df = df.dropna(subset=["label"])
    df = df[df["text"] != ""]
    df["label"] = df["label"].astype(int)

    df = df.drop_duplicates().reset_index(drop=True)
    return df


def build_models() -> dict[str, Any]:
    """Instantiate the candidate classifiers for spam detection."""
    return {
        "MultinomialNB": MultinomialNB(),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "LinearSVC (Calibrated)": CalibratedClassifierCV(
            LinearSVC(random_state=42), cv=5
        ),
    }


def print_metrics_table(results: list[dict[str, Any]]) -> None:
    """Print model evaluation metrics in a clean aligned table."""
    headers = ("Model", "Accuracy", "Precision", "Recall", "F1-Score")
    col_widths = (24, 10, 10, 10, 10)

    header_line = (
        f"{headers[0]:<{col_widths[0]}} "
        f"{headers[1]:>{col_widths[1]}} "
        f"{headers[2]:>{col_widths[2]}} "
        f"{headers[3]:>{col_widths[3]}} "
        f"{headers[4]:>{col_widths[4]}}"
    )
    separator = "-" * len(header_line)

    print("\nModel Comparison:")
    print(separator)
    print(header_line)
    print(separator)
    for row in results:
        print(
            f"{row['model']:<{col_widths[0]}} "
            f"{row['accuracy']:>{col_widths[1]}.4f} "
            f"{row['precision']:>{col_widths[2]}.4f} "
            f"{row['recall']:>{col_widths[3]}.4f} "
            f"{row['f1']:>{col_widths[4]}.4f}"
        )
    print(separator)


def train_and_evaluate(
    X_train: Any, X_test: Any, y_train: pd.Series, y_test: pd.Series
) -> tuple[list[dict[str, Any]], str, Any]:
    """Train all candidate models, print comparison metrics, and return the best model."""
    models = build_models()
    results: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        trained_models[name] = model
        results.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall": recall_score(y_test, y_pred, zero_division=0),
                "f1": f1_score(y_test, y_pred, zero_division=0),
            }
        )

    print_metrics_table(results)

    best_row = max(
        results, key=lambda r: (r["f1"], r["precision"], r["accuracy"])
    )
    best_name = best_row["model"]
    return results, best_name, trained_models[best_name]


def save_artifacts(model: Any, vectorizer: TfidfVectorizer, model_dir: Path = MODEL_DIR) -> None:
    """Persist the trained model and fitted TF-IDF vectorizer as pickle files."""
    model_dir.mkdir(parents=True, exist_ok=True)
    with (model_dir / "spam_model.pkl").open("wb") as model_file:
        pickle.dump(model, model_file)
    with (model_dir / "vectorizer.pkl").open("wb") as vec_file:
        pickle.dump(vectorizer, vec_file)


def main() -> None:
    """Run data preparation, feature extraction, model comparison, and artifact saving."""
    ensure_nltk_data()

    df = load_dataset(DATASET_DIR)
    print(
        f"Loaded {len(df)} unique messages "
        f"(ham={(df['label'] == 0).sum()}, spam={(df['label'] == 1).sum()})."
    )

    df["transformed_text"] = df["text"].apply(transform_text)

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["transformed_text"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    vectorizer = TfidfVectorizer(max_features=3000)
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    results, best_name, best_model = train_and_evaluate(
        X_train, X_test, y_train, y_test
    )
    best_metrics = next(r for r in results if r["model"] == best_name)
    print(
        f"\nBest model: {best_name} "
        f"(F1={best_metrics['f1']:.4f}, Accuracy={best_metrics['accuracy']:.4f})"
    )

    save_artifacts(best_model, vectorizer, MODEL_DIR)
    print(f"Saved model to {MODEL_DIR / 'spam_model.pkl'}")
    print(f"Saved vectorizer to {MODEL_DIR / 'vectorizer.pkl'}")


if __name__ == "__main__":
    main()
