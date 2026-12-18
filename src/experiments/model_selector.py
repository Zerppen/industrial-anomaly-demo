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
    return reasons

def _section_of(primary_metric: str) -> str:
    return "pixel" if primary_metric.startswith("pixel") else "image"


def ranking_key(result: dict[str, Any], primary_metric: str) -> tuple[float, float, float]:
    """Sort key: (primary, AUROC, precision), all higher-is-better.

    AUROC and precision are tie-breakers. They matter because under an
    FPR-constrained recall target the primary metric (e.g. image_recall) is
    often saturated at 1.0 across every feasible trial; without a tie-breaker
    the stable sort would keep whichever trial was listed first, which can be a
    worse-generalizing model.
    """
    section = _section_of(primary_metric)
    primary = metric_value(result, primary_metric)
    auc = result[section].get("roc_auc")
    auc = 0.0 if auc is None else float(auc)
    precision = float(result[section].get("precision", 0.0))
    return (primary, auc, precision)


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
    feasible.sort(key=lambda r: ranking_key(r, objective["primary_metric"]), reverse=True)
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