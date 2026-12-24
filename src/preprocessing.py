"""Clean both datasets, build the predictors and recreate the data splits.

The steps are the same as Parts 1-4 of churn_targeting_study.ipynb.

    python src/preprocessing.py            rebuild and compare with splits/
    python src/preprocessing.py --write    also save cleaned data to data/processed/
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SPLIT_DIR = ROOT / "splits"

FILES = {
    "Iran": "Customer Churn.csv",
    "IBM": "WA_Fn-UseC_-Telco-Customer-Churn.csv",
}
SHA256 = {
    "Iran": "90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1",
    "IBM": "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a",
}

MASTER_SEED = 20261010
N_PLANNED = 30    # repetitions in the seed plan
N_REPORTED = 25   # repetitions analysed in the paper (split IDs 0-24)
TEST_FRACTION = 0.20
VALIDATION_FRACTION = 0.25  # of the outer training data

IRAN_CONSERVATIVE = [
    "Call Failure", "Complains", "Subscription Length", "Charge Amount",
    "Seconds of Use", "Frequency of use", "Frequency of SMS",
    "Distinct Called Numbers", "Age Group", "Tariff Plan", "Age",
]
IRAN_ENGINEERED = [
    "Avg_Call_Duration", "SMS_Ratio", "Usage_Per_Month",
    "Complaint_Tenure_Interaction",
]
IBM_PREDICTORS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]


def load_raw(name):
    path = DATA_DIR / FILES[name]
    if not path.is_file():
        raise SystemExit(f"Missing {path}\nSee data/README.md for the download links.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[name]:
        print(f"Warning: {path.name} differs from the file used in the study.")
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.replace(r"\s+", " ", regex=True).str.strip()
    return frame


def clean_iran(raw):
    """Drop exact duplicate rows and use the source row number as the ID."""
    keep = ~raw.duplicated(keep="first").to_numpy()
    frame = raw.loc[keep].copy()
    frame.index = pd.Index(
        [f"IR_{row:06d}" for row in np.flatnonzero(keep)], name="Customer_ID"
    )
    frame["Churn"] = frame["Churn"].astype("int8")
    return frame


def clean_ibm(raw):
    """Encode churn as 0/1 and set blank TotalCharges at zero tenure to 0."""
    frame = raw.copy()
    for column in frame.select_dtypes(include=["object", "string"]).columns:
        frame[column] = frame[column].astype("string").str.strip()
    if frame["customerID"].duplicated().any():
        raise ValueError("IBM: repeated customer IDs.")
    frame.index = pd.Index(frame["customerID"].to_numpy(), name="Customer_ID")
    frame = frame.drop(columns="customerID")
    frame["Churn"] = frame["Churn"].map({"No": 0, "Yes": 1}).astype("int8")
    frame["TotalCharges"] = pd.to_numeric(
        frame["TotalCharges"].replace("", pd.NA)
    ).astype("float64")
    missing = frame["TotalCharges"].isna()
    if (missing & frame["tenure"].ne(0)).any():
        raise ValueError("IBM: missing TotalCharges for nonzero tenure.")
    frame.loc[missing, "TotalCharges"] = 0.0
    return frame


def safe_ratio(top, bottom):
    return top.div(bottom.replace(0, np.nan)).fillna(0.0)


def add_iran_features(frame):
    out = frame.copy()
    out["Avg_Call_Duration"] = safe_ratio(out["Seconds of Use"], out["Frequency of use"])
    out["SMS_Ratio"] = safe_ratio(
        out["Frequency of SMS"], out["Frequency of use"] + out["Frequency of SMS"]
    )
    out["Usage_Per_Month"] = safe_ratio(out["Seconds of Use"], out["Subscription Length"])
    out["Complaint_Tenure_Interaction"] = out["Complains"] * out["Subscription Length"]
    return out


def build_datasets():
    """Return cleaned data, predictor sets, targets and business values."""
    clean = {"Iran": clean_iran(load_raw("Iran")), "IBM": clean_ibm(load_raw("IBM"))}
    iran = add_iran_features(clean["Iran"][IRAN_CONSERVATIVE + ["Status"]])
    features = {
        "Iran_Conservative": iran[IRAN_CONSERVATIVE + IRAN_ENGINEERED].copy(),
        "Iran_Full": iran[IRAN_CONSERVATIVE + IRAN_ENGINEERED + ["Status"]].copy(),
        "IBM_Primary": clean["IBM"][IBM_PREDICTORS].copy(),
    }
    targets = {name: frame["Churn"].rename("y") for name, frame in clean.items()}
    values = {
        "Iran": clean["Iran"][["Customer Value"]].rename(
            columns={"Customer Value": "V_primary"}
        ),
        "IBM": clean["IBM"][["MonthlyCharges", "TotalCharges"]].rename(
            columns={"MonthlyCharges": "V_primary", "TotalCharges": "V_totalcharges"}
        ),
    }
    return clean, features, targets, values


def seed_plan():
    children = np.random.SeedSequence(MASTER_SEED).spawn(N_PLANNED)
    rows = []
    for split_id, child in enumerate(children):
        outer, policy = child.generate_state(2)
        rows.append({
            "split_id": split_id,
            "outer_seed": int(outer),
            "policy_seed": int(policy),
            "used_in_paper": split_id < N_REPORTED,
        })
    return pd.DataFrame(rows)


def make_split(target, outer_seed, policy_seed):
    """60% development, 20% policy validation, 20% test, stratified by churn."""
    outer_train, test = train_test_split(
        target.index.to_numpy(), test_size=TEST_FRACTION,
        stratify=target.to_numpy(), random_state=outer_seed,
    )
    development, validation = train_test_split(
        outer_train, test_size=VALIDATION_FRACTION,
        stratify=target.loc[outer_train].to_numpy(), random_state=policy_seed,
    )
    return {"development": development, "policy_validation": validation, "test": test}


def split_table(target):
    """One row per customer, one column per reported repetition."""
    table = pd.DataFrame(index=target.index)
    for row in seed_plan().query("used_in_paper").itertuples():
        parts = make_split(target, row.outer_seed, row.policy_seed)
        column = pd.Series("", index=target.index, dtype=object)
        for part, ids in parts.items():
            column.loc[ids] = part
        table[f"split_{row.split_id:02d}"] = column
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", action="store_true",
                        help="save the cleaned data to data/processed/")
    args = parser.parse_args()

    clean, features, targets, values = build_datasets()
    for name, target in targets.items():
        print(f"{name}: {len(target)} customers, {int(target.sum())} churners "
              f"({100 * target.mean():.2f}%)")

    ok = seed_plan().equals(pd.read_csv(SPLIT_DIR / "split_seeds.csv"))
    print("Split seeds match:", ok)
    for name, target in targets.items():
        saved = pd.read_csv(SPLIT_DIR / f"{name.lower()}_splits.csv", index_col=0)
        same = split_table(target).equals(saved)
        print(f"{name} fold assignments match:", same)
        ok = ok and same

    if args.write:
        out = DATA_DIR / "processed"
        out.mkdir(exist_ok=True)
        for name, frame in features.items():
            dataset = "IBM" if name.startswith("IBM") else "Iran"
            frame.join(values[dataset]).join(targets[dataset]).to_csv(out / f"{name}.csv")
        print("Saved cleaned data to", out.relative_to(ROOT))

    if not ok:
        raise SystemExit("Some files differ from the study.")


if __name__ == "__main__":
    main()
