"""Checks derived from the course lab book ("Tiền xử lý dữ liệu"), not from the notebooks.

Each test names the requirement it covers (G = general/submission, T = tabular part (a),
X = text part (b)). Requirements marked [Nâng cao] in the lab book are bonus items; their
tests are marked "advanced" so a missing bonus item is reported separately.

Run the notebooks first (python tests/run_notebooks.py), then: pytest tests -v
The static tests (repo structure, README, requirements) do not need the executed copies.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import nbformat
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "book"
EXEC = Path(__file__).resolve().parent / "_executed"

TAB_NOTEBOOKS = ["01_EDA_tabular", "02_preprocessing_tabular"]
TEXT_NOTEBOOKS = ["03_text_preprocessing"]

# Libraries the lab book allows. The lecturer ruled in the course chat that only listed
# libraries may be used (methods missing from them must be written by hand on top of
# them), that Hugging Face libraries are allowed (tokenizers for BPE, the Sentence
# Transformer model) and that dependencies installed with them are allowed too.
ALLOWED_IMPORTS = {
    "numpy", "pandas", "matplotlib", "seaborn", "sklearn", "scipy", "statsmodels",
    "nltk", "spacy", "missingno", "imblearn", "datasets", "kagglehub", "kaggle",
    "huggingface_hub", "torch", "tensorflow", "tokenizers",
    "sentence_transformers", "cv2", "PIL",
    # standard library and the repository's own helper package
    "src", "os", "sys", "re", "io", "json", "math", "time", "pathlib", "collections",
    "itertools", "warnings", "string", "random", "functools", "typing", "html",
    "urllib", "__future__", "unicodedata", "textwrap", "dataclasses", "zipfile", "shutil",
}


# ---------------------------------------------------------------------------- helpers

def _load(name: str, executed: bool) -> nbformat.NotebookNode:
    path = (EXEC if executed else BOOK) / f"{name}.ipynb"
    if not path.exists():
        pytest.skip(f"{path} not found (run tests/run_notebooks.py first)")
    return nbformat.read(path, as_version=4)


def code_of(names: list[str]) -> str:
    return "\n".join(c.source for n in names for c in _load(n, False).cells if c.cell_type == "code")


def markdown_of(names: list[str]) -> str:
    return "\n".join(c.source for n in names for c in _load(n, False).cells if c.cell_type == "markdown")


def outputs_of(names: list[str]) -> str:
    parts = []
    for n in names:
        for c in _load(n, True).cells:
            for o in c.get("outputs", []):
                if "text" in o:
                    parts.append(o["text"])
                data = o.get("data", {})
                for key in ("text/plain", "text/html"):
                    if key in data:
                        parts.append(data[key])
    return "\n".join(parts)


def variables_of(name: str) -> dict:
    path = EXEC / f"{name}.vars.json"
    if not path.exists():
        pytest.skip("variables dump missing (run tests/run_notebooks.py first)")
    return json.loads(path.read_text(encoding="utf-8"))


def has_all(text: str, patterns: list[str]) -> list[str]:
    """Return the patterns (regex, case-insensitive) that do NOT occur in text."""
    return [p for p in patterns if not re.search(p, text, flags=re.I | re.S)]


# ------------------------------------------------------------- G: submission rules

def test_G1_readme_has_required_sections():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    missing = has_all(readme, [r"MSSV", r"\d{8}", r"kaggle\.com|huggingface\.co",
                               r"pip install", r"jupyter-book build|jb build",
                               r"github\.io"])
    assert not missing, f"README lacks: {missing}"


def test_G2_requirements_pin_every_package():
    lines = [l.strip() for l in (ROOT / "requirements.txt").read_text().splitlines()
             if l.strip() and not l.startswith("#")]
    unpinned = [l for l in lines if "==" not in l]
    assert lines and not unpinned, f"unpinned: {unpinned}"


def test_G3_book_structure():
    for f in ["_config.yml", "_toc.yml", "index.md"]:
        assert (BOOK / f).exists(), f
    assert any(BOOK.glob("report.*")), "report chapter missing"
    toc = (BOOK / "_toc.yml").read_text(encoding="utf-8")
    for n in TAB_NOTEBOOKS + TEXT_NOTEBOOKS + ["report"]:
        assert n in toc, f"{n} not in _toc.yml"


def test_G4_no_raw_data_committed():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    data_like = [f for f in files if re.search(r"\.(csv|parquet|zip|gz|feather|pkl|xlsx|tsv)$", f)]
    big = [f for f in files if (ROOT / f).exists() and (ROOT / f).stat().st_size > 5_000_000]
    assert not data_like and not big, f"data files in git: {data_like + big}"
    assert "CLAUDE.md" not in files


def test_G4_download_code_is_in_book():
    code = code_of(TAB_NOTEBOOKS + TEXT_NOTEBOOKS)
    assert re.search(r"load_weather|load_dataset|kagglehub|read_csv\(\s*['\"]http", code)
    assert re.search(r"load_tweets|load_dataset|kagglehub", code)


def test_G4_data_source_is_huggingface_or_kaggle():
    src = (ROOT / "src" / "data.py").read_text(encoding="utf-8")
    assert re.search(r"huggingface|load_dataset|kagglehub|/kaggle/input", src)


@pytest.mark.parametrize("name", TAB_NOTEBOOKS + TEXT_NOTEBOOKS)
def test_G5_notebook_runs_without_error(name):
    timings = json.loads((EXEC / "timings.json").read_text()) if (EXEC / "timings.json").exists() else {}
    if name not in timings:
        pytest.skip("not executed yet")
    assert timings[name]["ok"], timings[name]["error"]
    nb = _load(name, True)
    errors = [o for c in nb.cells for o in c.get("outputs", []) if o.get("output_type") == "error"]
    assert not errors


@pytest.mark.parametrize("name", TAB_NOTEBOOKS + TEXT_NOTEBOOKS)
def test_G6_results_stored_in_variables(name):
    v = variables_of(name)
    numeric = [k for k, e in v.items() if "value" in e]
    tables = [k for k, e in v.items() if e["type"] in ("DataFrame", "Series", "dict")]
    assert len(numeric) >= 5 and len(tables) >= 5, (len(numeric), len(tables))


@pytest.mark.parametrize("name", TAB_NOTEBOOKS + TEXT_NOTEBOOKS)
def test_G7_markdown_code_markdown_rhythm(name):
    nb = _load(name, False)
    md = [c for c in nb.cells if c.cell_type == "markdown"]
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert len(md) >= len(code) * 0.5, (len(md), len(code))
    assert "$" in "".join(c.source for c in md), "no math formulas in markdown"
    # Split the chapter at level-2 headings. Every technique section that has code must
    # also have a markdown cell after its first code cell (the analysis of the results).
    sections, current = [], None
    for c in nb.cells:
        if c.cell_type == "markdown" and re.match(r"^##\s", c.source):
            current = {"title": c.source.splitlines()[0], "cells": [c]}
            sections.append(current)
        elif current is not None:
            current["cells"].append(c)
    no_analysis = []
    for sec in sections:
        kinds = [c.cell_type for c in sec["cells"]]
        if "code" not in kinds or re.search(r"Tổng hợp|Tóm tắt|Chuẩn bị|^## 0", sec["title"]):
            continue
        if "markdown" not in kinds[kinds.index("code"):]:
            no_analysis.append(sec["title"])
    assert not no_analysis, f"sections without an analysis cell: {no_analysis}"


@pytest.mark.parametrize("name", TAB_NOTEBOOKS + TEXT_NOTEBOOKS)
def test_G8_only_allowed_libraries(name):
    code = code_of([name])
    mods = set(re.findall(r"^\s*(?:from|import)\s+([A-Za-z_][\w]*)", code, flags=re.M))
    assert not (mods - ALLOWED_IMPORTS), mods - ALLOWED_IMPORTS


def test_G8_helper_modules_only_allowed_libraries():
    code = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "src").glob("*.py"))
    mods = set(re.findall(r"^\s*(?:from|import)\s+([A-Za-z_][\w]*)", code, flags=re.M))
    assert not (mods - ALLOWED_IMPORTS), mods - ALLOWED_IMPORTS


def test_G9_report_discusses_both_parts():
    report = next(BOOK.glob("report.*")).read_text(encoding="utf-8")
    assert len(report) > 3000
    assert not has_all(report, [r"bảng|tabular", r"văn bản|text", r"so sánh"])


def test_G10_no_emoji_in_code():
    code = code_of(TAB_NOTEBOOKS + TEXT_NOTEBOOKS) + "".join(
        p.read_text(encoding="utf-8") for p in (ROOT / "src").glob("*.py"))
    emoji = re.findall(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", code)
    assert not emoji, emoji[:5]


# --------------------------------------------------- T: part (a), tabular data

@pytest.fixture(scope="module")
def weather():
    import sys
    sys.path.insert(0, str(ROOT))
    from src.data import load_weather
    return load_weather(verbose=False)


def test_T0_dataset_constraints(weather):
    target = "RainTomorrow"
    features = weather.drop(columns=[target])
    assert features.shape[1] >= 10, "fewer than 10 attributes"
    assert len(weather) >= 10_000, "fewer than 10,000 records"
    num = features.select_dtypes("number").shape[1]
    cat = features.select_dtypes(exclude="number").shape[1]
    assert num >= 1 and cat >= 1, "needs both numeric and categorical attributes"
    assert weather.isna().mean().max() >= 0.05, "no attribute with >= 5% missing"


def test_T1_normality_tests():
    code = code_of(["01_EDA_tabular"])
    assert re.search(r"normaltest", code), "D'Agostino-Pearson (n > 5000) missing"
    assert re.search(r"shapiro", code), "Shapiro-Wilk branch (n <= 5000) missing"
    out = outputs_of(["01_EDA_tabular"])
    assert re.search(r"chuẩn|normal", out, re.I)
    md = markdown_of(TAB_NOTEBOOKS)
    assert re.search(r"(chuẩn hóa|scal).{0,400}(normaltest|shapiro|D.Agostino|không chuẩn|phân phối)", md, re.I | re.S), \
        "normality result not linked to the choice of scaling"


def test_T2_correlation_heatmaps():
    code = code_of(["01_EDA_tabular"])
    assert not has_all(code, [r"pearson", r"spearman", r"heatmap", r"0\.9"])


def test_T3_missing_values():
    code = code_of(["01_EDA_tabular"])
    assert not has_all(code, [r"msno\.matrix|missingno", r"mcar"])
    md = markdown_of(["01_EDA_tabular"])
    assert not has_all(md, [r"MCAR", r"MAR", r"MNAR"])


def test_T4_five_imputation_strategies():
    code = code_of(["02_preprocessing_tabular"])
    assert not has_all(code, [r"mean", r"median", r"most_frequent|mode", r"KNNImputer",
                              r"IterativeImputer", r"0\.1\b|10\s*%|frac\w*\s*=\s*0\.1", r"rmse|mean_squared_error"])
    for k in (3, 5, 10):
        assert re.search(rf"n_neighbors\s*=\s*{k}\b", code) or re.search(r"\[\s*3\s*,\s*5\s*,\s*10\s*\]", code), f"kNN k={k}"
    out = outputs_of(["02_preprocessing_tabular"])
    assert re.search(r"knn.{0,20}3", out, re.I) and re.search(r"mice|iterative", out, re.I)


def test_T5_outlier_methods():
    code = code_of(["02_preprocessing_tabular"])
    assert not has_all(code, [r"IQR|quantile\(0\.25", r"z.?score|zscore", r"IsolationForest",
                              r"LocalOutlierFactor", r"DBSCAN", r"jaccard", r"ks_2samp"])
    assert re.search(r"0\.01\s*,\s*0\.05\s*,\s*0\.1", code), "contamination grid"
    assert re.search(r"10\s*,\s*20\s*,\s*50", code), "n_neighbors grid"


def test_T6_scaling_methods():
    code = code_of(["02_preprocessing_tabular"])
    assert not has_all(code, [r"MinMaxScaler", r"StandardScaler", r"RobustScaler",
                              r"QuantileTransformer", r"uniform", r"normal", r"levene", r"violin"])


def test_T7_encoding_methods():
    code = code_of(["02_preprocessing_tabular"])
    assert not has_all(code, [r"OneHot|get_dummies", r"Ordinal", r"target.?enc|TargetEncoder",
                              r"binary", r"freq", r"variance_inflation_factor|vif"])
    # target encoding must be cross-fitted
    assert re.search(r"TargetEncoder|KFold|StratifiedKFold|cv\s*=", code)


def test_T8_feature_selection():
    code = code_of(["02_preprocessing_tabular"])
    assert not has_all(code, [r"f_classif", r"chi2", r"mutual_info", r"RandomForest",
                              r"GradientBoosting|HistGradientBoosting", r"RFECV", r"PCA", r"TSNE",
                              r"f1", r"cv\s*=\s*5|n_splits\s*=\s*5|StratifiedKFold\(\s*5"])


@pytest.mark.advanced
def test_T9_imbalance_advanced():
    code = code_of(["02_preprocessing_tabular"])
    assert not has_all(code, [r"SMOTE", r"ADASYN", r"RandomUnderSampler", r"precision",
                              r"recall", r"roc_auc"])


# ------------------------------------------------------- X: part (b), text data

@pytest.fixture(scope="module")
def tweets():
    import sys
    sys.path.insert(0, str(ROOT))
    from src.data import load_tweets
    return load_tweets(verbose=False)


def test_X0_dataset_constraints(tweets):
    assert len(tweets) >= 10_000
    assert tweets["airline_sentiment"].nunique() >= 2


def test_X1_length_by_class_mann_whitney():
    code = code_of(TEXT_NOTEBOOKS)
    assert not has_all(code, [r"mannwhitneyu", r"len\(|str\.len|split\(\)"])


def test_X2_wordcloud_top50_ttr():
    code = code_of(TEXT_NOTEBOOKS)
    assert not has_all(code, [r"draw_word_cloud", r"50", r"ttr|type.?token"])


def test_X3_zipf():
    code = code_of(TEXT_NOTEBOOKS)
    assert not has_all(code, [r"zipf", r"log"])


def test_X4_normalisation_pipeline():
    code = code_of(TEXT_NOTEBOOKS) + (ROOT / "src" / "text_utils.py").read_text(encoding="utf-8")
    assert not has_all(code, [r"lower", r"html|<", r"http|url", r"@", r"#", r"\\d|digit|number",
                              r"\\s\+|whitespace"])
    out = outputs_of(TEXT_NOTEBOOKS)
    assert re.search(r"vocab|từ vựng", out, re.I)


def test_X5_tokenization_strategies():
    code = code_of(TEXT_NOTEBOOKS)
    assert not has_all(code, [r"word_tokenize|TweetTokenizer|spacy", r"sent_tokenize",
                              r"list\(|char", r"tokenizers|BPE", r"oov"])


def test_X6_stopwords():
    code = code_of(TEXT_NOTEBOOKS)
    assert not has_all(code, [r"stopwords|stop_words", r"mutual_info|\bMI\b", r"MultinomialNB|NB"])


def test_X7_stemming_lemmatization():
    code = code_of(TEXT_NOTEBOOKS)
    assert not has_all(code, [r"PorterStemmer", r"SnowballStemmer", r"WordNetLemmatizer",
                              r"collision", r"LogisticRegression", r"cv\s*=\s*5|n_splits\s*=\s*5"])


def test_X8_vectorisation():
    code = code_of(TEXT_NOTEBOOKS)
    assert not has_all(code, [r"CountVectorizer", r"TfidfVectorizer", r"ngram_range",
                              r"Word2Vec", r"sparsity|nnz", r"cosine_similarity", r"TSNE",
                              r"silhouette_score"])
    for n in (1, 2, 3):
        assert re.search(rf"\(\s*1\s*,\s*{n}\s*\)|\(\s*{n}\s*,\s*{n}\s*\)", code), f"n-gram {n}"


@pytest.mark.advanced
def test_X9_sentence_transformer_advanced():
    code = code_of(TEXT_NOTEBOOKS)
    assert not has_all(code, [r"sentence_transformers|SentenceTransformer", r"MiniLM",
                              r"KMeans", r"LinearSVC"])
