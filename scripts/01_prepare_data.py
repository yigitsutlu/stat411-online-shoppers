from pathlib import Path

import numpy as np
import pandas as pd

SEED = 411
rng = np.random.default_rng(SEED)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "online_shoppers_intention.csv"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW)

n_dup = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print(f"Exact duplicate rows removed: {n_dup}")

df.insert(0, "SessionID", np.arange(1, len(df) + 1))

df = df.drop(columns=["OperatingSystems", "Browser"])

for col in ["Region", "TrafficType"]:
    df[col] = df[col].astype("category")

df["Revenue"] = df["Revenue"].astype(int)
df["Weekend"] = df["Weekend"].astype(int)

df.to_csv(OUT_DIR / "shoppers_complete_truth.csv", index=False)


def mcar(series: pd.Series, rate: float) -> pd.Series:
    n_miss = int(round(rate * len(series)))
    idx = rng.choice(series.index.to_numpy(), size=n_miss, replace=False)
    out = series.copy()
    out.loc[idx] = np.nan
    return out


def mar(series: pd.Series, driver_is_high: pd.Series, rate: float, ratio: float = 3.0) -> pd.Series:
    w = np.where(driver_is_high.to_numpy(), ratio, 1.0)
    p = w / w.sum()
    n_miss = int(round(rate * len(series)))
    idx = rng.choice(series.index.to_numpy(), size=n_miss, replace=False, p=p)
    out = series.copy()
    out.loc[idx] = np.nan
    return out


df["ProductRelated_Duration"] = mcar(df["ProductRelated_Duration"], 0.16)
df["Region"] = mcar(df["Region"], 0.13)
df["BounceRates"] = mcar(df["BounceRates"], 0.16)

df["Administrative_Duration"] = mar(
    df["Administrative_Duration"], df["VisitorType"].eq("New_Visitor"), 0.20
)
df["ExitRates"] = mar(df["ExitRates"], df["Month"].isin(["Nov", "Dec"]), 0.18)
df["Informational_Duration"] = mar(
    df["Informational_Duration"], df["ProductRelated"] > df["ProductRelated"].median(), 0.17
)

df["Region"] = df["Region"].astype("category")

out_path = OUT_DIR / "shoppers_with_missing.csv"
df.to_csv(out_path, index=False)

qual = ["Month", "Region", "TrafficType", "VisitorType", "Weekend"]
print(f"Saved: {out_path}")
print(f"Shape: {df.shape}  (rows, columns incl. response)")
print(f"Qualitative predictors ({len(qual)}): {qual}")
print(f"Response: Revenue  -> share of 1s = {df['Revenue'].mean():.3f}")
print("\nMissing rate per variable:")
na = df.isna().mean().mul(100).round(2)
print(na[na > 0].to_string())
print(f"\nRows with >= 1 missing value: {df.isna().any(axis=1).mean() * 100:.2f}%")
data_cols = [c for c in df.columns if c != "SessionID"]
print(f"Missing cells over all data cells (15 predictors + response): "
      f"{df[data_cols].isna().to_numpy().mean() * 100:.2f}%")
print(f"Missing cells over the 15 predictors only: "
      f"{df[data_cols].drop(columns='Revenue').isna().to_numpy().mean() * 100:.2f}%")
