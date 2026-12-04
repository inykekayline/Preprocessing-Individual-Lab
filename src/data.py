"""Download and load the datasets used in the book.

Raw data is never committed to the repository. Each loader downloads the data from a
public source the first time it runs, checks that it has the expected shape, and caches
it as a CSV file in data/raw/. Later runs read the cached file.

Sources are tried in order, and the first one that returns data of the expected shape wins:

1. Kaggle input folder: when the notebook runs on Kaggle with the dataset attached
   ("Add Input"), the CSV is already under /kaggle/input, so nothing is downloaded.
2. Hugging Face: the public copy, downloaded with the `datasets` library.
3. Kaggle: the original dataset, downloaded with `kagglehub` (public datasets need no login).
4. A public mirror of the same file on GitHub, used only if the others are unreachable.
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RAW_DIR, ensure_dirs

KAGGLE_INPUT_DIR = Path("/kaggle/input")


def _find_in_kaggle_input(filename: str) -> pd.DataFrame:
    """Read `filename` from an attached Kaggle dataset (only exists inside a Kaggle notebook)."""
    if not KAGGLE_INPUT_DIR.exists():
        raise FileNotFoundError("not running on Kaggle")
    matches = sorted(KAGGLE_INPUT_DIR.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"{filename} not found under {KAGGLE_INPUT_DIR}")
    return pd.read_csv(matches[0])


def _from_kagglehub(handle: str, filename: str) -> pd.DataFrame:
    import kagglehub

    folder = Path(kagglehub.dataset_download(handle))
    return pd.read_csv(next(folder.rglob(filename)))


# ---------------------------------------------------------------------------
# Part (a): Rain in Australia (weatherAUS)
# ---------------------------------------------------------------------------

WEATHER_KAGGLE_URL = "https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package"
WEATHER_KAGGLE_HANDLE = "jsphyg/weather-dataset-rattle-package"
WEATHER_HF_REPO = "smilegeng/weatherAUS"
WEATHER_MIRROR_URL = (
    "https://media.githubusercontent.com/media/Chrisolande/"
    "australian-rainfall-dynamics/HEAD/data/weatherAUS.csv"
)
WEATHER_FILE = "weatherAUS.csv"
WEATHER_SHAPE = (145_460, 23)
WEATHER_COLUMNS = [
    "Date", "Location", "MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine",
    "WindGustDir", "WindGustSpeed", "WindDir9am", "WindDir3pm", "WindSpeed9am",
    "WindSpeed3pm", "Humidity9am", "Humidity3pm", "Pressure9am", "Pressure3pm",
    "Cloud9am", "Cloud3pm", "Temp9am", "Temp3pm", "RainToday", "RainTomorrow",
]
WEATHER_CATEGORICAL = ["Location", "WindGustDir", "WindDir9am", "WindDir3pm", "RainToday"]


def _normalise_weather(df: pd.DataFrame) -> pd.DataFrame:
    """Give every source the same layout: same columns, NaN for missing, numeric floats."""
    df = df[[c for c in WEATHER_COLUMNS if c in df.columns]].copy()
    df = df.replace({"NA": np.nan, "": np.nan})
    numeric = [c for c in WEATHER_COLUMNS if c not in WEATHER_CATEGORICAL + ["Date", "RainTomorrow"]]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    return df


def _weather_from_hf() -> pd.DataFrame:
    from datasets import load_dataset

    ds = load_dataset(WEATHER_HF_REPO, split="train")
    return ds.to_pandas()


def _weather_from_mirror() -> pd.DataFrame:
    with urllib.request.urlopen(WEATHER_MIRROR_URL, timeout=120) as resp:
        return pd.read_csv(io.BytesIO(resp.read()))


def load_weather(verbose: bool = True) -> pd.DataFrame:
    """Return the weatherAUS dataset (145,460 rows x 23 columns)."""
    ensure_dirs()
    path = RAW_DIR / WEATHER_FILE
    if not path.exists():
        errors = []
        sources = [
            ("Kaggle input folder", lambda: _find_in_kaggle_input("weatherAUS.csv")),
            ("Hugging Face", _weather_from_hf),
            ("Kaggle (kagglehub)", lambda: _from_kagglehub(WEATHER_KAGGLE_HANDLE, "weatherAUS.csv")),
            ("GitHub mirror", _weather_from_mirror),
        ]
        for name, loader in sources:
            try:
                df = _normalise_weather(loader())
            except Exception as exc:  # network or format problem: try the next source
                errors.append(f"{name}: {exc}")
                continue
            if df.shape == WEATHER_SHAPE and list(df.columns) == WEATHER_COLUMNS:
                df.to_csv(path, index=False)
                if verbose:
                    for err in errors:
                        print(f"Skipped source {err}")
                    print(f"Downloaded weatherAUS from {name} -> {path}")
                break
            errors.append(f"{name}: unexpected shape {df.shape}")
        else:
            raise RuntimeError("Could not download weatherAUS:\n" + "\n".join(errors))
    df = pd.read_csv(path)
    if verbose:
        print(f"weatherAUS: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


# ---------------------------------------------------------------------------
# Part (b): Twitter US Airline Sentiment
# ---------------------------------------------------------------------------

TWEETS_KAGGLE_URL = "https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment"
TWEETS_KAGGLE_HANDLE = "crowdflower/twitter-airline-sentiment"
TWEETS_HF_REPO = "osanseviero/twitter-airline-sentiment"
TWEETS_MIRROR_URL = (
    "https://raw.githubusercontent.com/satyajeetkrjha/"
    "kaggle-Twitter-US-Airline-Sentiment-/master/Tweets.csv"
)
TWEETS_FILE = "airline_tweets.csv"
TWEETS_ROWS = 14_640
TWEETS_COLUMNS = ["tweet_id", "airline_sentiment", "airline", "text"]
TWEETS_LABELS = {"negative", "neutral", "positive"}


def _tweets_from_hf() -> pd.DataFrame:
    from datasets import load_dataset

    return load_dataset(TWEETS_HF_REPO, split="train").to_pandas()


def _tweets_from_mirror() -> pd.DataFrame:
    with urllib.request.urlopen(TWEETS_MIRROR_URL, timeout=120) as resp:
        return pd.read_csv(io.BytesIO(resp.read()))


def load_tweets(verbose: bool = True) -> pd.DataFrame:
    """Return the Twitter US Airline Sentiment dataset (14,640 tweets, 3 labels)."""
    ensure_dirs()
    path = RAW_DIR / TWEETS_FILE
    if not path.exists():
        errors = []
        sources = [
            ("Kaggle input folder", lambda: _find_in_kaggle_input("Tweets.csv")),
            ("Hugging Face", _tweets_from_hf),
            ("Kaggle (kagglehub)", lambda: _from_kagglehub(TWEETS_KAGGLE_HANDLE, "Tweets.csv")),
            ("GitHub mirror", _tweets_from_mirror),
        ]
        for name, loader in sources:
            try:
                df = loader()
                df = df[TWEETS_COLUMNS].copy()
            except Exception as exc:  # network or format problem: try the next source
                errors.append(f"{name}: {exc}")
                continue
            ok = len(df) == TWEETS_ROWS and set(df["airline_sentiment"].dropna()) == TWEETS_LABELS \
                and df["airline_sentiment"].notna().all() and df["text"].notna().all()
            if ok:
                df.to_csv(path, index=False)
                if verbose:
                    for err in errors:
                        print(f"Skipped source {err}")
                    print(f"Downloaded airline tweets from {name} -> {path}")
                break
            errors.append(f"{name}: unexpected content, {len(df)} rows")
        else:
            raise RuntimeError("Could not download airline tweets:\n" + "\n".join(errors))
    df = pd.read_csv(path, dtype={"tweet_id": "int64"})
    if verbose:
        print(f"Airline tweets: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df
