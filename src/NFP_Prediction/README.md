# NFP Prediction

A dependency-light Python module for producing the requested NFP forecast fields:

- predicted initial NFP
- forecast confidence interval
- economists' consensus
- predicted NFP surprise
- expected first revision
- expected cumulative revision
- positive and negative contributing factors

Units are thousands of jobs, matching the US establishment survey release.

## Usage

```python
from src.NFP_Prediction import forecast_nfp

report = forecast_nfp(
    predicted_initial_nfp=180,
    consensus=[175, 180, 185],
    contributing_factors={
        "household hiring": 25,
        "strike activity": -18,
    },
)
print(report.as_dict())
```

With historical rows and factor columns, `forecast_nfp` fits a least-squares model:

```python
historical = [
    {"initial_nfp": 150, "weekly_hours": 34.2, "claims": 220, "first_revision": 10, "final_nfp": 165},
    {"initial_nfp": 180, "weekly_hours": 34.4, "claims": 205, "first_revision": 5, "final_nfp": 182},
]
report = forecast_nfp(
    consensus=175,
    contributing_factors={"weekly_hours": 34.3, "claims": 210},
    historical_data=historical,
)
```

The latest row supplies the input values for a forecast. Revision expectations are calculated from `first_revision` or `initial_nfp`/`first_revision_nfp`, and cumulative revisions from `cumulative_revision` or `initial_nfp`/`final_nfp`.

## Command line

Supply a JSON object as a file or on stdin:

```powershell
Get-Content input.json | python src/NFP_Prediction/nfp_prediction.py
```
