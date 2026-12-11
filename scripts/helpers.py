from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"

NUMERIC = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
]
CATEGORICAL = ["Month", "Region", "TrafficType", "VisitorType", "Weekend"]
TARGET = "Revenue"

MONTH_ORDER = ["Feb", "Mar", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load(name: str) -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / f"{name}.csv", dtype={"Region": "string", "TrafficType": "string"})
    df["Month"] = pd.Categorical(df["Month"], categories=MONTH_ORDER, ordered=False)
    for col in ["Region", "TrafficType"]:
        levels = sorted(df[col].dropna().unique(), key=lambda v: (not str(v).isdigit(), int(v) if str(v).isdigit() else 0))
        df[col] = pd.Categorical(df[col], categories=levels)
    df["VisitorType"] = df["VisitorType"].astype("category")
    df["Weekend"] = df["Weekend"].astype(int)
    df[TARGET] = df[TARGET].astype(int)
    return df


def save_fig(fig, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
