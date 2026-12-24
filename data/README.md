# Datasets

Download both files and place them in this folder with exactly these names:

| File name | Source |
|---|---|
| `Customer Churn.csv` | [Iranian Churn, UCI](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | [Telco Customer Churn, IBM](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) (rename after downloading) |

`src/preprocessing.py` warns you if a file is not byte-for-byte the one used in the study,
then checks whether the resulting splits still match.
