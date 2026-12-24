"""Recompute the main results from the stored predictions (no training).

Uses the files in predictions/ and model_selection/ to
  1. repeat the penalty (lambda) selection on the validation customers,
  2. select the top 10/20/30% of test customers with every method,
  3. recompute the classification metrics and value capture,
  4. repeat the corrected t-tests with the Holm adjustment,
and prints the results. The chosen lambdas are compared with model_selection/.
If a results/ folder with the study tables is present, those are compared too.

    python src/reproduce_results.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (0.10, 0.20, 0.30)
LAMBDAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
TUNED = ("UA_lambda", "LCB_style", "Ambiguity", "MeanVariance")
FIXED = ("Risk", "Value", "RV", "UA_original", "BootstrapMean")
KEYS = ["Analysis", "Split_ID", "Value_proxy", "Budget_fraction", "Method"]


def read(path):
    return pd.read_csv(ROOT / path, float_precision="round_trip", encoding="utf-8-sig")


def method_score(method, d, scale, lam):
    """Ranking score of one method. No outcome labels are used."""
    p, m, u, v = (d[c].to_numpy() for c in ("p_hat", "p_boot_mean", "u_std", "V"))
    rv = p * v
    if method == "Risk":
        return p
    if method == "Value":
        return v
    if method == "RV":
        return rv
    if method == "UA_original":
        return rv * (1 - u)
    if method == "BootstrapMean":
        return m * v
    if method == "UA_lambda":
        return rv * (1 - lam * u)
    if method == "LCB_style":
        return (p - lam * u) * v
    if method == "Ambiguity":
        return rv * (1 - lam * p * (1 - p))
    if method == "MeanVariance":
        return m * v - lam * u**2 * v**2 / scale
    raise ValueError(method)


def value_capture(d, scores, budget):
    """Share of all churner value found in the top-K customers.

    K is rounded down and ties are broken by customer ID.
    """
    k = int(np.floor(budget * len(d)))
    top = np.lexsort((d["Customer_ID"].to_numpy(dtype=str), -scores))[:k]
    churner_value = (d["y"] * d["V"]).to_numpy()
    return churner_value[top].sum() / churner_value.sum()


def settings(predictions):
    """Yield the customers of each analysis, split and value proxy."""
    for (analysis, split_id), d in predictions.groupby(["Analysis", "Split_ID"]):
        for proxy in ("V_primary", "V_totalcharges"):
            if d[proxy].notna().all():
                yield analysis, split_id, proxy, d.assign(V=d[proxy])


def choose_lambdas(validation, scales):
    """Best validation value capture; the smallest lambda wins ties."""
    rows = []
    for analysis, split_id, proxy, d in settings(validation):
        scale = scales[(analysis, split_id, proxy)]
        for budget in BUDGETS:
            for method in TUNED:
                vc = [value_capture(d, method_score(method, d, scale, lam), budget)
                      for lam in LAMBDAS]
                best = next(i for i, x in enumerate(vc) if x >= max(vc) - 1e-12)
                rows.append((analysis, split_id, proxy, budget, method, LAMBDAS[best]))
    return pd.DataFrame(rows, columns=KEYS + ["Lambda"])


def evaluate_targeting(test, scales, lambdas):
    lookup = lambdas.set_index(KEYS)["Lambda"].to_dict()
    rows = []
    for analysis, split_id, proxy, d in settings(test):
        scale = scales[(analysis, split_id, proxy)]
        for budget in BUDGETS:
            for method in FIXED + TUNED:
                key = (analysis, split_id, proxy, budget, method)
                scores = method_score(method, d, scale, lookup.get(key, 0.0))
                rows.append((*key, 100 * value_capture(d, scores, budget)))
    return pd.DataFrame(rows, columns=KEYS + ["VC_pct"])


def corrected_tests(targeting, ratios):
    """Nadeau-Bengio corrected t-tests, Holm-adjusted over 156 comparisons."""
    pairs = [(m, "RV") for m in FIXED + TUNED if m != "RV"] + [
        ("UA_lambda", b) for b in
        ("UA_original", "BootstrapMean", "MeanVariance", "Ambiguity", "LCB_style")
    ]
    wide = targeting.pivot(index=KEYS[:4], columns="Method", values="VC_pct")
    rows = []
    for (analysis, proxy, budget), g in wide.groupby(
        ["Analysis", "Value_proxy", "Budget_fraction"]
    ):
        for method, baseline in pairs:
            d = (g[method] - g[baseline]).to_numpy()
            n, mean = len(d), d.mean()
            p, half = 1.0, np.nan
            if np.abs(d).max() > 1e-8:
                se = np.sqrt((1 / n + ratios[analysis]) * d.var(ddof=1))
                p = 2 * student_t.sf(abs(mean / se), df=n - 1)
                half = student_t.ppf(0.975, df=n - 1) * se
            rows.append((analysis, proxy, budget, method, baseline,
                         mean, mean - half, mean + half, p))
    out = pd.DataFrame(rows, columns=[
        "Analysis", "Value_proxy", "Budget_fraction", "Method", "Baseline",
        "Mean_delta_pp", "CI95_low_pp", "CI95_high_pp", "P_two_sided"])
    p = out["P_two_sided"].to_numpy()
    order = np.argsort(p)
    holm = np.empty(len(p))
    holm[order] = np.minimum(
        1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    out["P_Holm"] = holm
    return out


def compare(label, mine, path, keys, columns):
    if not (ROOT / path).is_file():
        print(f"[computed] {label} ({len(mine)} rows)")
        return True
    published = read(path)
    if "Method" in published:
        published = published[published["Method"] != "Random_expected"]
    merged = mine.merge(published, on=keys, suffixes=("", "_published"),
                        how="outer", indicator=True)
    same_rows = bool(merged["_merge"].eq("both").all())
    same_values = same_rows and all(
        np.allclose(merged[c], merged[f"{c}_published"],
                    rtol=1e-7, atol=1e-9, equal_nan=True) for c in columns)
    print(f"[{'OK' if same_values else 'DIFFERENT'}] {label} ({len(mine)} rows)")
    return same_values


def main():
    test = read("predictions/test_predictions.csv")
    validation = read("predictions/validation_predictions.csv")
    scales = read("model_selection/value_scales.csv").set_index(KEYS[:3])[
        "Development_value_scale"].to_dict()
    checks = []

    lambdas = choose_lambdas(validation, scales)
    checks.append(compare("Lambda selection", lambdas,
                          "model_selection/selected_lambdas.csv", KEYS, ["Lambda"]))

    metrics = pd.DataFrame([
        (a, s, average_precision_score(d.y, d.p_hat), roc_auc_score(d.y, d.p_hat),
         brier_score_loss(d.y, d.p_hat))
        for (a, s), d in test.groupby(["Analysis", "Split_ID"])
    ], columns=["Analysis", "Split_ID", "AP", "ROC_AUC", "Brier"])
    checks.append(compare("Classification metrics", metrics,
                          "results/classification_by_split.csv",
                          ["Analysis", "Split_ID"], ["AP", "ROC_AUC", "Brier"]))

    targeting = evaluate_targeting(test, scales, lambdas)
    checks.append(compare("Value capture", targeting,
                          "results/targeting_by_split.csv",
                          KEYS, ["VC_pct"]))

    # Test size divided by outer-training size (development + validation).
    sizes = {n: read(f"splits/{n}_splits.csv")["split_00"].value_counts()
             for n in ("iran", "ibm")}
    ratio = {n: s["test"] / (s["development"] + s["policy_validation"])
             for n, s in sizes.items()}
    ratios = {"IBM_Primary": ratio["ibm"], "Iran_Conservative": ratio["iran"],
              "Iran_Full": ratio["iran"]}
    tests = corrected_tests(targeting, ratios)
    checks.append(compare(
        "Corrected comparisons", tests, "results/corrected_comparisons.csv",
        ["Analysis", "Value_proxy", "Budget_fraction", "Method", "Baseline"],
        ["Mean_delta_pp", "CI95_low_pp", "CI95_high_pp", "P_Holm"]))
    print(f"Significant after Holm: {(tests.P_Holm < 0.05).sum()} of {len(tests)}")

    print("\nClassification metrics, mean over 25 splits")
    print(metrics.groupby("Analysis")[["AP", "ROC_AUC", "Brier"]].mean().round(4).to_string())

    print("\nMean value capture (%) over 25 splits")
    print(targeting.pivot_table(
        index=["Analysis", "Value_proxy", "Budget_fraction"],
        columns="Method", values="VC_pct")[list(FIXED + TUNED)].round(2).to_string())

    if not all(checks):
        raise SystemExit("Some results differ from the stored tables.")


if __name__ == "__main__":
    main()
