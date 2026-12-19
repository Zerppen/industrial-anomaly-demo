"""Constraint-aware model selection with hard rejection gates.

Constraints are applied as hard filters (not weighted into the score), so a
business requirement like max_fpr is never diluted by a composite objective.
If no trial satisfies every constraint, NoFeasibleModelError is raised so the
caller can report failure instead of silently returning a "best" model.
"""

from __future__ import annotations

from typing import Any

PRIMARY_FIELDS = {
    "image_recall": ("image", "recall"), "image_precision": ("image", "precision"),
    "image_f1": ("image", "f1"), "image_auroc": ("image", "roc_auc"),
    "pixel_recall": ("pixel", "recall"), "pixel_precision": ("pixel", "precision"),
    "pixel_f1": ("pixel", "f1"), "pixel_auroc": ("pixel", "roc_auc"),
}

class NoFeasibleModelError(RuntimeError):
    """Raised when no parameter combination satisfies all constraints."""

def metric_value(result: dict[str, Any], primary_metric: str) -> float:
    if primary_metric not in PRIMARY_FIELDS:
        raise ValueError(f"Unknown primary_metric {primary_metric!r}; choose from {sorted(PRIMARY_FIELDS)}")
    section, field = PRIMARY_FIELDS[primary_metric]
    value = result[section][field]
    return 0.0 if value is None else float(value)

def check_constraints(result: dict[str, Any], constraints: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    image = result["image"]
    if result.get("image_threshold", {}).get("feasible") is False:
        reasons.append("image threshold infeasible: "
                       + str(result["image_threshold"].get("constraint_violation", "unknown")))
    max_fpr = constraints.get("max_fpr")
    if max_fpr is not None and image["false_positive_rate"] > max_fpr + 1e-12:
        reasons.append(f"image fpr {image['false_positive_rate']:.4f} > max_fpr {max_fpr}")
    max_latency = constraints.get("max_inference_latency_ms")
    latency = result.get("inference_latency_ms")
    if max_latency is not None and latency is not None and latency > max_latency:
        reasons.append(f"inference latency {latency:.1f}ms > limit {max_latency}ms")
    max_mb = constraints.get("max_memory_bank_size_mb")
    bank_mb = result.get("memory_bank_size_mb", 0.0)
    if max_mb is not None and bank_mb > max_mb:
        reasons.append(f"memory bank {bank_mb:.1f}MB > limit {max_mb}MB")
    min_pixel_auroc = constraints.get("min_pixel_auroc")
    pixel_auc = result.get("pixel", {}).get("roc_auc")
    if min_pixel_auroc is not None and (pixel_auc is None or pixel_auc < min_pixel_auroc - 1e-12):
        reasons.append(f"pixel auroc {pixel_auc} < min_pixel_auroc {min_pixel_auroc}")
    # Pixel AUROC alone is inflated by the huge true-negative background: a
    # model can clear 0.95 while localising poorly. Gate on the imbalance-aware
    # average precision and on the F1 at the chosen pixel threshold as well.
    pixel = result.get("pixel", {})
    min_pixel_ap = constraints.get("min_pixel_average_precision")
    pixel_ap = pixel.get("average_precision")
    if min_pixel_ap is not None and (pixel_ap is None or pixel_ap < min_pixel_ap - 1e-12):
        reasons.append(f"pixel average_precision {pixel_ap} < min_pixel_average_precision {min_pixel_ap}")
    min_pixel_f1 = constraints.get("min_pixel_f1")
    pixel_f1 = pixel.get("f1")
    if min_pixel_f1 is not None and (pixel_f1 is None or pixel_f1 < min_pixel_f1 - 1e-12):
        reasons.append(f"pixel f1 {pixel_f1} < min_pixel_f1 {min_pixel_f1}")
    return reasons

def _section_of(primary_metric: str) -> str:
    return "pixel" if primary_metric.startswith("pixel") else "image"


def ranking_key(result: dict[str, Any], primary_metric: str) -> tuple[float, ...]:
    """Sort key, all higher-is-better: (primary, -image FPR, own AUROC, own
    precision, other-section AUROC, other-section precision).

    The own-section AUROC/precision tie-breakers fix the saturation problem: under
    an FPR-constrained recall target the primary metric (e.g. image_recall) is
    often 1.0 across every feasible trial, so without a tie-breaker a stable
    sort keeps whichever was listed first -- potentially a worse model.

    Lower image FPR is preferred immediately after the primary metric so models
    that sit exactly on the FPR constraint lose to ones with headroom when the
    primary scores are equal (small val sets overfit thresholds at the boundary).

    The other-section tie-breakers add cross-section quality: when ranking by an
    image metric, prefer the candidate whose pixel AUROC is also higher, so the
    image-optimal choice does not silently sacrifice pixel-level detection.
    """
    section = _section_of(primary_metric)
    other = "pixel" if section == "image" else "image"

    def _auc(sec: str) -> float:
        value = result.get(sec, {}).get("roc_auc")
        return 0.0 if value is None else float(value)

    def _prec(sec: str) -> float:
        return float(result.get(sec, {}).get("precision", 0.0))

    def _ap(sec: str) -> float:
        value = result.get(sec, {}).get("average_precision")
        return 0.0 if value is None else float(value)

    image_fpr = float(result.get("image", {}).get("false_positive_rate", 1.0))
    return (
        metric_value(result, primary_metric),
        -image_fpr,
        _auc(section), _prec(section),
        _auc(other), _prec(other), _ap(other),
    )


def rank(results: list[dict[str, Any]], objective: dict[str, Any],
         constraints: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    feasible: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for result in results:
        reasons = check_constraints(result, constraints)
        if reasons:
            rejected.append({**result, "rejection_reasons": reasons})
        else:
            feasible.append(result)
    key = lambda r: ranking_key(r, objective["primary_metric"])
    feasible.sort(key=key, reverse=True)
    rejected.sort(key=key, reverse=True)
    return feasible, rejected

def select(results: list[dict[str, Any]], objective: dict[str, Any],
           constraints: dict[str, Any]) -> dict[str, Any]:
    feasible, rejected = rank(results, objective, constraints)
    if not feasible:
        top = "; ".join(r["rejection_reasons"][0] for r in rejected[:5]) if rejected else "no trials ran"
        raise NoFeasibleModelError(
            f"No parameter combination satisfies the constraints "
            f"({len(rejected)} rejected, 0 feasible). Top reasons: {top}"
        )
    return feasible[0]