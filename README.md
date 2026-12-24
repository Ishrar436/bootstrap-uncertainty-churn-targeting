# Bootstrap Uncertainty Adjustment for Value-Aware Telecom Churn Targeting

Code, fold assignments, random seeds and stored predictions for the paper
**"Bootstrap Uncertainty Adjustment for Value-Aware Telecom Churn Targeting: A Repeated-Split Evaluation"**
by Ishrar Islam, Sani Alam and Sifat Rahman Ahona, American International University-Bangladesh (AIUB).

## The question

A telecom company can only contact some of its customers. A common rule ranks them by
**Risk × Value (RV)**: the calibrated churn probability times the customer's value.
We test whether also penalising *uncertain* predictions, measured with 100 bootstrap refits,
finds more of the value held by customers who actually churn.

## Method

```mermaid
flowchart TD
    A[Iranian Churn and IBM Telco data] --> B[Cleaning and predictor sets]
    B --> C[25 stratified splits<br/>60% development / 20% validation / 20% test]
    C --> D[Tune LR, RF, XGBoost, CatBoost<br/>5-fold CV on development data]
    D --> E[Choose sigmoid or isotonic calibration<br/>and the best model by out-of-fold AP]
    E --> F[100 bootstrap refits<br/>mean probability and standard deviation u]
    F --> G[Score customers<br/>Risk, Value, RV and uncertainty-aware rules]
    G --> H[Choose penalty λ on validation customers]
    H --> I[Refit on development + validation]
    I --> J[Contact the top 10%, 20% or 30% of test customers]
    J --> K[Value capture, MP/EMP, corrected t-tests with Holm]
```

With calibrated probability `p`, value `V`, bootstrap mean `m`, bootstrap standard deviation `u`
and median positive development value `a`:

| Name in the files | Ranking score |
|---|---|
| `Risk` | p |
| `Value` | V |
| `RV` | p · V |
| `UA_original` | p · V · (1 − u) |
| `UA_lambda` | p · V · (1 − λu) |
| `BootstrapMean` | m · V |
| `LCB_style` | (p − λu) · V |
| `Ambiguity` | p · V · (1 − λp(1 − p)) |
| `MeanVariance` | m · V − λu²V² / a |

λ is chosen from {0, 0.25, 0.5, 1, 2, 4}.

Two analyses use the Iranian data: *Conservative* leaves out the `Status` predictor and is the
primary one; *Full* includes it as a sensitivity check. For IBM Telco, customer value is
MonthlyCharges, with TotalCharges as a sensitivity check.

## Repository contents

| Path | Contents |
|---|---|
| `churn_targeting_study.ipynb` | The full study with its saved outputs |
| `src/preprocessing.py` | Data cleaning, predictor sets and data splits |
| `src/reproduce_results.py` | Repeats the evaluation from the stored predictions |
| `splits/` | Random seeds and the role of every customer in each of the 25 splits |
| `predictions/` | Validation and test predictions: `p_hat`, `p_boot_mean`, `u_std` |
| `model_selection/` | Selected model, calibration, hyperparameters and λ for each split |
| `data/` | Download links; the datasets are not included |

## Quick check (no training)

The study used Python 3.13.7.

```bash
pip install -r requirements.txt
python src/reproduce_results.py
```

This repeats the λ selection, metrics, value capture and significance tests from the stored
predictions and prints them. It takes well under a minute.

To check the cleaning and the fold assignments, download the datasets
(see [data/README.md](data/README.md)) and run:

```bash
python src/preprocessing.py
```

## The notebook

The notebook is the original record of the experiments, not a one-click script.

- **Run time:** one split took about two hours on our computer, so all 25 take roughly 50 hours.
- **Checkpoints:** the fitted models (about 1 GB) are not included. The cells that restore a
  session, export results or draw figures need them. If you train again, replace the run folder
  name `20261011_123523_131fd8d1`, and the dated export folders, with your own.
- **Visible errors:** two cells show an error from the original run: a strict save/load comparison
  that failed on differences below 1e-15 (split 7), and a blocked file write (split 24). The cells
  labelled J123A and J129 resume from the saved work.
- **Paths:** personal folder paths were replaced with relative ones. The calculations were not changed.

## Random seeds

The master seed is `20261010`; it generates the seeds in `splits/split_seeds.csv`. The plan lists
30 repetitions, and the paper reports the first 25 (IDs 0–24). The split-0 conditional bootstrap
uses seed `20261019`.

## Data

- **Iranian Churn**, UCI Machine Learning Repository, [doi:10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z)
- **Telco Customer Churn**, IBM, [GitHub](https://github.com/IBM/telco-customer-churn-on-icp4d)

Please follow the terms of the original providers.

## Citation

The paper is not published yet. Citation details will be added here after publication.
