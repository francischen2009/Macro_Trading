"""NFP (nonfarm payrolls) prediction utilities.

The module is intentionally dependency-light.  It can make a transparent forecast
from a consensus estimate and/or a small historical dataset, and exposes named
helpers for each requested NFP output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import NormalDist, mean, median
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class ContributingFactor:
    """A factor's direction and estimated effect in thousands of jobs."""

    name: str
    contribution: float
    description: str = ""

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "contribution": round(self.contribution, 3),
            "description": self.description,
        }


@dataclass
class NFPPrediction:
    """Complete NFP forecast report."""

    predicted_initial_nfp: float
    confidence_interval: tuple[float, float]
    economists_consensus: float
    predicted_nfp_surprise: float
    expected_first_revision: float
    expected_cumulative_revision: float
    positive_factors: list[ContributingFactor] = field(default_factory=list)
    negative_factors: list[ContributingFactor] = field(default_factory=list)
    confidence_level: float = 0.95

    def as_dict(self) -> dict:
        return {
            "predicted_initial_nfp": round(self.predicted_initial_nfp, 3),
            "confidence_interval": [
                round(self.confidence_interval[0], 3),
                round(self.confidence_interval[1], 3),
            ],
            "economists_consensus": round(self.economists_consensus, 3),
            "predicted_nfp_surprise": round(self.predicted_nfp_surprise, 3),
            "expected_first_revision": round(self.expected_first_revision, 3),
            "expected_cumulative_revision": round(self.expected_cumulative_revision, 3),
            "positive_contributing_factors": [f.as_dict() for f in self.positive_factors],
            "negative_contributing_factors": [f.as_dict() for f in self.negative_factors],
            "confidence_level": self.confidence_level,
        }


def _rows(records: Iterable[Mapping] | object | None) -> list[dict]:
    """Convert lists or pandas-like objects to ordinary dictionaries."""
    if records is None:
        return []
    if isinstance(records, Mapping):
        return [dict(records)]
    if hasattr(records, "to_dict"):
        try:
            return list(records.to_dict(orient="records"))
        except (TypeError, AttributeError):
            pass
    return [dict(row) for row in records]


def _finite(value: object, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if result != result or result in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite")
    return result


def _linear_regression(rows: list[dict], feature_names: Sequence[str], target_name: str):
    """Fit a small ordinary least-squares model without NumPy or pandas."""
    data = []
    for row in rows:
        if target_name not in row:
            continue
        try:
            y = _finite(row[target_name], target_name)
            x = [_finite(row[name], name) for name in feature_names]
        except ValueError:
            continue
        data.append(([1.0] + x, y))
    if len(data) < len(feature_names) + 2:
        return None

    # Gaussian elimination on the normal equations with partial pivoting.
    p = len(feature_names) + 1
    a = [[0.0] * (p + 1) for _ in range(p)]
    for x, y in data:
        for i in range(p):
            for j in range(p):
                a[i][j] += x[i] * x[j]
            a[i][p] += x[i] * y
    for i in range(p):
        pivot = max(range(i, p), key=lambda r: abs(a[r][i]))
        if abs(a[pivot][i]) < 1e-12:
            return None
        a[i], a[pivot] = a[pivot], a[i]
        divisor = a[i][i]
        for j in range(i, p + 1):
            a[i][j] /= divisor
        for k in range(p):
            if k == i:
                continue
            factor = a[k][i]
            for j in range(i, p + 1):
                a[k][j] -= factor * a[i][j]

    coefficients = [a[i][p] for i in range(p)]
    residuals = [y - sum(coefficient * x[i] for i, coefficient in enumerate(x))
                 for x, y in data]
    residual_std = (sum(r * r for r in residuals) / max(1, len(residuals) - p)) ** 0.5
    return coefficients, residual_std


def _normalise_factors(factors: Mapping | Sequence | None) -> dict:
    if not factors:
        return {}
    if isinstance(factors, Mapping):
        return dict(factors)
    result = {}
    for item in factors:
        if isinstance(item, Mapping):
            name = item.get("name") or item.get("factor")
            contribution = item.get("contribution", item.get("effect", item.get("impact"), 0))
            if name is not None:
                result[str(name)] = contribution
    return result


def _factor_objects(factors: Mapping, descriptions: Mapping | None = None) -> tuple[list, list]:
    positive, negative = [], []
    for name, value in factors.items():
        try:
            contribution = float(value)
        except (TypeError, ValueError):
            continue
        if abs(contribution) < 1e-12:
            continue
        description = (descriptions or {}).get(name, "")
        obj = ContributingFactor(str(name), contribution, str(description))
        (positive if contribution > 0 else negative).append(obj)
    positive.sort(key=lambda f: f.contribution, reverse=True)
    negative.sort(key=lambda f: f.contribution)
    return positive, negative


def economists_consensus(consensus: float | Sequence[float] | Mapping | None,
                         historical_data: Iterable[Mapping] | object | None = None) -> float:
    """Return a numeric consensus, preferring a supplied median or estimate."""
    if consensus is not None:
        if isinstance(consensus, Sequence) and not isinstance(consensus, (str, bytes)):
            values = [_finite(v, "consensus") for v in consensus]
            if not values:
                raise ValueError("consensus cannot be empty")
            return median(values)
        if isinstance(consensus, Mapping):
            values = consensus.get("forecasts") or consensus.get("estimates")
            if values is not None:
                return economists_consensus(values)
            for key in ("median", "consensus", "mean", "estimate", "average"):
                if key in consensus:
                    return _finite(consensus[key], f"consensus.{key}")
        return _finite(consensus, "consensus")

    rows = _rows(historical_data)
    for key in ("consensus", "economists_consensus", "consensus_nfp"):
        values = []
        for row in rows:
            if key in row:
                values.append(_finite(row[key], key))
        if values:
            return median(values)
    raise ValueError("economists' consensus is required")


def forecast_confidence_interval(prediction: float, confidence_level: float = 0.95,
                                 standard_error: float = 100.0) -> tuple[float, float]:
    """Build a symmetric normal confidence interval around a forecast."""
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1")
    prediction = _finite(prediction, "predicted_initial_nfp")
    standard_error = _finite(standard_error, "standard_error")
    if standard_error < 0:
        raise ValueError("standard_error cannot be negative")
    z = NormalDist().inv_cdf((1.0 + confidence_level) / 2.0)
    margin = z * standard_error
    return prediction - margin, prediction + margin


def predicted_nfp_surprise(predicted: float, consensus: float) -> float:
    """Return predicted initial NFP minus economists' consensus."""
    return _finite(predicted, "predicted_initial_nfp") - _finite(consensus, "consensus")


def expected_first_revision(historical_data: Iterable[Mapping] | object | None = None,
                            default: float = 0.0) -> float:
    """Estimate first revision from the historical mean of initial-to-first revisions."""
    rows = _rows(historical_data)
    values = []
    for row in rows:
        if "first_revision" in row:
            values.append(_finite(row["first_revision"], "first_revision"))
        elif "initial_nfp" in row and "first_revision_nfp" in row:
            values.append(_finite(row["first_revision_nfp"], "first_revision_nfp") -
                          _finite(row["initial_nfp"], "initial_nfp"))
    return mean(values) if values else _finite(default, "default")


def expected_cumulative_revision(historical_data: Iterable[Mapping] | object | None = None,
                                 default: float = 0.0) -> float:
    """Estimate cumulative revision from historical initial-to-final revisions."""
    rows = _rows(historical_data)
    values = []
    for row in rows:
        if "cumulative_revision" in row:
            values.append(_finite(row["cumulative_revision"], "cumulative_revision"))
        elif "initial_nfp" in row:
            final = row.get("final_nfp", row.get("final_revision_nfp", row.get("latest_nfp")))
            if final is not None:
                values.append(_finite(final, "final_nfp") - _finite(row["initial_nfp"], "initial_nfp"))
    return mean(values) if values else _finite(default, "default")


def _model_prediction(rows: list[dict], factors: Mapping, target_name: str,
                      prediction: float | None) -> tuple[float | None, float | None, dict]:
    if prediction is not None:
        return prediction, None, _normalise_factors(factors)
    feature_names = [str(name) for name in factors]
    if not feature_names:
        return None, None, {}
    model = _linear_regression(rows, feature_names, target_name)
    if model is None:
        total = sum(_finite(v, "factor") for v in factors.values())
        return total if len(rows) == 0 else None, None, _normalise_factors(factors)

    coefficients, residual_std = model
    latest = rows[-1] if rows else {}
    predicted = coefficients[0]
    model_factors = {}
    means = {}
    for name in feature_names:
        values = [_finite(row[name], name) for row in rows if name in row]
        means[name] = mean(values) if values else 0.0
    for i, name in enumerate(feature_names, start=1):
        latest_value = _finite(latest.get(name, means[name]), name)
        contribution = coefficients[i] * (latest_value - means[name])
        model_factors[name] = contribution
        predicted += coefficients[i] * latest_value
    return predicted, residual_std, model_factors


def forecast_nfp(consensus: float | Sequence[float] | Mapping | None = None,
                 contributing_factors: Mapping | Sequence | None = None,
                 historical_data: Iterable[Mapping] | object | None = None,
                 predicted_initial_nfp: float | None = None,
                 confidence_level: float = 0.95,
                 standard_error: float | None = None,
                 default_first_revision: float = 0.0,
                 default_cumulative_revision: float = 0.0,
                 factor_descriptions: Mapping | None = None,
                 target_column: str = "initial_nfp") -> NFPPrediction:
    """Create a complete NFP forecast report.

    Pass ``predicted_initial_nfp`` for a direct model result.  Otherwise, a
    historical dataset plus contributing-factors dict is used to fit a small
    least-squares model.  In all cases, consensus and revisions are explicit and
    auditable.
    """
    rows = _rows(historical_data)
    consensus_value = economists_consensus(consensus, rows)
    raw_factors = _normalise_factors(contributing_factors)

    direct_model = predicted_initial_nfp is not None
    predicted, residual_std, model_factors = _model_prediction(
        rows, raw_factors, target_column, float(predicted_initial_nfp) if direct_model else None
    )

    if predicted is None:
        if rows:
            targets = [_finite(row[target_column], target_column)
                       for row in rows if target_column in row]
            predicted = mean(targets) if targets else consensus_value
        else:
            predicted = consensus_value

    if standard_error is None:
        if residual_std is not None:
            standard_error = residual_std
        else:
            historical_values = [_finite(row[target_column], target_column)
                                 for row in rows if target_column in row]
            if len(historical_values) > 1:
                avg = mean(historical_values)
                standard_error = (sum((v - avg) ** 2 for v in historical_values)
                                  / (len(historical_values) - 1)) ** 0.5
            else:
                standard_error = 100.0

    interval = forecast_confidence_interval(predicted, confidence_level, standard_error)
    surprise = predicted_nfp_surprise(predicted, consensus_value)
    first_revision = expected_first_revision(rows, default_first_revision)
    cumulative_revision = expected_cumulative_revision(rows, default_cumulative_revision)
    positive, negative = _factor_objects(model_factors, factor_descriptions)

    return NFPPrediction(
        predicted_initial_nfp=predicted,
        confidence_interval=interval,
        economists_consensus=consensus_value,
        predicted_nfp_surprise=surprise,
        expected_first_revision=first_revision,
        expected_cumulative_revision=cumulative_revision,
        positive_factors=positive,
        negative_factors=negative,
        confidence_level=confidence_level,
    )


# Public, purpose-named wrappers make the requested outputs easy to consume.
def predict_initial_nfp(**kwargs) -> float:
    return forecast_nfp(**kwargs).predicted_initial_nfp


def most_important_contributing_factors(report: NFPPrediction, limit: int = 5) -> dict:
    """Return the largest positive and negative effects in the forecast."""
    if limit < 0:
        raise ValueError("limit cannot be negative")
    return {
        "positive": [factor.as_dict() for factor in report.positive_factors[:limit]],
        "negative": [factor.as_dict() for factor in report.negative_factors[:limit]],
    }


def main() -> None:
    """Print a forecast from a JSON file supplied on stdin or as a path argument."""
    import json
    import sys

    if len(sys.argv) > 1:
        with open(sys.argv[1], "r", encoding="utf-8") as source:
            payload = json.load(source)
    else:
        payload = json.load(sys.stdin)
    print(json.dumps(forecast_nfp(**payload).as_dict(), indent=2))


if __name__ == "__main__":
    main()
