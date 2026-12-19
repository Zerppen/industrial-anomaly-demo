"""Auto experiment pipeline: feature cache -> param search -> threshold
calibration -> constraint-aware model selection -> reproducible artifacts.

Usage:
  python scripts/auto_train.py --config configs/auto_search.yaml --dry-run
  python scripts/auto_train.py --config configs/auto_search.yaml --category candle
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.visa_dataset import VisADataset
from src.engine.common import PROJECT_ROOT
from src.features import feature_cache
from src.memory_bank import kcenter_greedy, random_sampler
from src.experiments import evaluator, metrics, model_selector, searcher, threshold_optimizer


def _yaml_safe(obj):
    """Recursively convert pathlib.Path to str so yaml.safe_dump can serialize."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _yaml_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_yaml_safe(v) for v in obj]
    return obj


def load_auto_config(path: str | Path) -> dict:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    for section in ("data", "outputs"):
        if section in config and "root" in config[section]:
            value = Path(config[section]["root"])
            config[section]["root"] = value if value.is_absolute() else PROJECT_ROOT / value
    if "experiment" in config and "outputs_root" in config["experiment"]:
        value = Path(config["experiment"]["outputs_root"])
        config["experiment"]["outputs_root"] = value if value.is_absolute() else PROJECT_ROOT / value
    return config

def environment() -> dict:
    return {
        "python": sys.version.split()[0],
        "torch": version("torch"),
        "anomalib": version("anomalib"),
        "numpy": version("numpy"),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

def _sample_paths(dataset: VisADataset) -> list[str]:
    return [str(path) for path, _, _ in dataset.samples]

def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        try:
            torch.mps.synchronize()
        except Exception:
            pass

def measure_latency_ms(model, loader: DataLoader, device: torch.device,
                       warmup: int = 3, runs: int = 20, latency_batch: int = 1) -> float:
    # Measure on a single-image slice by default: the production operating
    # point is one part at a time, so amortised batch latency would flatter
    # large memory banks and hide their per-image cost.
    images = next(iter(loader))[0][: max(1, latency_batch)]
    for _ in range(max(0, warmup)):
        model.predict(images)
    times: list[float] = []
    for _ in range(max(1, runs)):
        _sync(device)
        start = time.perf_counter()
        model.predict(images)
        _sync(device)
        times.append((time.perf_counter() - start) * 1000.0)
    return float(np.mean(times) / max(images.shape[0], 1))  # ms per image

def _calibrate(scores: dict, threshold_cfg: dict, objective: dict,
               constraints: dict) -> tuple[dict, dict]:
    img_strategy = threshold_cfg.get("strategy", "maximize_recall_under_fpr_constraint")
    image_point = threshold_optimizer.select_threshold(
        scores["image_labels"], scores["image_scores"], img_strategy,
        target_recall=threshold_cfg.get("target_recall", objective.get("target_recall")),
        max_fpr=threshold_cfg.get("max_fpr", constraints.get("max_fpr")),
    )
    pixel_point = threshold_optimizer.select_threshold(
        scores["pixel_labels"], scores["pixel_scores"],
        threshold_cfg.get("pixel_strategy", "f1"),
        target_recall=threshold_cfg.get("pixel_target_recall", 0.9),
    )
    pixel_point.setdefault("feasible", True)
    return image_point, pixel_point


def _configure_runtime(runtime: dict) -> None:
    """Tune PyTorch for Apple MPS / 24 GB unified memory."""
    threads = int(runtime.get("cpu_threads", 4))
    if threads > 0:
        torch.set_num_threads(threads)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def prefetch_backbone_weights(
    trials: list,
    runtime: dict,
    device_override: str | None = None,
) -> None:
    """Warm the torch/timm/HF hub cache for every unique backbone in ``trials``.

    Feature cache stores extracted patch embeddings, not ImageNet weight files.
    Prefetching weights is the right production step before an offline or long
    search: fail fast if weights are missing, and avoid mid-run downloads.
    """
    seen: set[tuple] = set()
    for trial in trials:
        key = (str(trial["backbone"]), tuple(trial["layers"]), bool(trial["pretrained"]))
        if key in seen:
            continue
        seen.add(key)
        backbone, layers, pretrained = key
        print(f"Prefetching backbone weights: {backbone} layers={list(layers)} "
              f"pretrained={pretrained}")
        model = searcher.build_trial_model(trial, runtime, device_override)
        del model
        gc.collect()


def _category_artifacts(config: dict, category: str) -> Path:
    return (Path(config["experiment"]["outputs_root"])
            / config["experiment"]["name"] / category)


def _load_baseline(category: str) -> dict | None:
    """Original (non-auto) model test metrics, for progress comparison."""
    path = PROJECT_ROOT / "outputs" / "evaluations" / category / "metrics.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    img, pix = data.get("image_level", {}), data.get("pixel_level", {})
    return {"image_roc_auc": img.get("roc_auc"), "image_f1": img.get("f1"),
            "image_recall": img.get("recall"),
            "pixel_roc_auc": pix.get("roc_auc"), "pixel_f1": pix.get("f1")}


def run_category(config: dict, category: str, device_override: str | None = None,
                 trials: list | None = None, report_name: str = "report.json",
                 write_best: bool = True) -> dict:
    runtime = config["runtime"]
    _configure_runtime(runtime)
    seed = int(config.get("seed", 42))
    objective = config["objective"]
    constraints = config["constraints"]
    threshold_cfg = config.get("threshold", {})
    eval_cfg = config.get("evaluation", {})
    batch_size = int(config.get("batch_size", eval_cfg.get("batch_size", 4)))
    workers = int(runtime.get("num_workers", 0))
    pixel_metric_size = int(eval_cfg.get("pixel_metric_size", 128))
    eff_target_recall = threshold_cfg.get("target_recall", objective.get("target_recall"))
    eff_max_fpr = threshold_cfg.get("max_fpr", constraints.get("max_fpr"))
    print(f"[{category}] objective={objective['primary_metric']} "
          f"(target_recall={objective.get('target_recall')}), "
          f"image-threshold strategy={threshold_cfg.get('strategy')} "
          f"target_recall={eff_target_recall} max_fpr={eff_max_fpr}")

    outputs_root = Path(config.get("outputs", {}).get("root", "outputs"))
    if not outputs_root.is_absolute():
        outputs_root = PROJECT_ROOT / outputs_root
    artifacts_root = Path(config["experiment"]["outputs_root"]) / config["experiment"]["name"] / category
    (artifacts_root / "banks").mkdir(parents=True, exist_ok=True)
    (artifacts_root / "scores").mkdir(parents=True, exist_ok=True)
    (artifacts_root / "trials").mkdir(parents=True, exist_ok=True)

    if trials is None:
        trials = searcher.expand_grid(config["search"])
    print(f"[{category}] {len(trials)} trial(s) across "
          f"{len(searcher.group_by_feature(trials))} feature group(s) "
          f"(report={report_name})")
    prefetch_backbone_weights(trials, runtime, device_override)

    results: list[dict] = []
    for fkey, group in searcher.group_by_feature(trials).items():
        first = group[0]
        image_size = int(first["image_size"])
        train_ds = VisADataset(config["data"]["root"], category, "train", image_size)
        val_ds = VisADataset(config["data"]["root"], category, "val", image_size)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                                  pin_memory=False, persistent_workers=workers > 0)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                                pin_memory=False, persistent_workers=workers > 0)
        cache_dir = feature_cache.cache_dir(
            outputs_root, category, first["backbone"], image_size, first["layers"], "train",
            pretrained=bool(first["pretrained"]))
        train_fp = feature_cache.paths_fingerprint(_sample_paths(train_ds))
        if not feature_cache.is_valid(cache_dir, train_fp):
            print(f"[{category}] extracting train features ({fkey}) -> {cache_dir}")
            model = searcher.build_trial_model(first, runtime, device_override)
            feature_cache.extract_features(model, train_loader, cache_dir, train_fp)
            del model
            gc.collect()
        total_patches = feature_cache.total_count(cache_dir)
        val_fp = feature_cache.paths_fingerprint(_sample_paths(val_ds))

        for trial in group:
            bkey = searcher.bank_key(trial, seed)
            skey = searcher.scoring_key(trial, seed)
            bank_path = artifacts_root / "banks" / f"{bkey}.pt"
            if bank_path.is_file():
                bank = torch.load(bank_path, map_location="cpu", weights_only=True)["bank"]
            else:
                capacity = searcher.trial_capacity(trial, total_patches)
                arrays = feature_cache.iter_arrays(cache_dir)
                if trial["coreset_sampling"] == "kcenter":
                    bank = kcenter_greedy.build_kcenter_bank(
                        arrays, capacity, int(trial["coreset_candidate_size"]), seed)
                else:
                    bank = random_sampler.build_random_bank(arrays, capacity, seed)
                torch.save({"bank": bank, "meta": searcher.trial_to_json(trial),
                            "total_patches": total_patches, "capacity": capacity,
                            "actual_bank_size": int(bank.shape[0]),
                            "feature_fingerprint": train_fp}, bank_path)

            model = searcher.build_trial_model(trial, runtime, device_override)
            model.set_memory_bank(bank)
            score_dir = artifacts_root / "scores" / skey
            score_meta = {"scoring_key": skey, "val_fingerprint": val_fp,
                          "pixel_metric_size": pixel_metric_size}
            cached_scores = evaluator.load_scores(score_dir, score_meta)
            if cached_scores is None:
                print(f"[{category}] scoring validation ({skey})")
                cached_scores = evaluator.score_validation_set(model, val_loader, pixel_metric_size)
                evaluator.save_scores(score_dir, cached_scores, score_meta)

            image_point, pixel_point = _calibrate(cached_scores, threshold_cfg, objective, constraints)
            image_metrics = metrics.classification_metrics(
                cached_scores["image_labels"], cached_scores["image_scores"], image_point["threshold"])
            pixel_metrics = metrics.classification_metrics(
                cached_scores["pixel_labels"], cached_scores["pixel_scores"], pixel_point["threshold"])

            latency_batch = max(1, int(eval_cfg.get("latency_batch", 1)))
            latency_path = score_dir / f"latency_batch{latency_batch}.json"
            if latency_path.is_file():
                latency_ms = float(json.loads(latency_path.read_text(encoding="utf-8"))["ms_per_image"])
            else:
                latency_ms = measure_latency_ms(
                    model, val_loader, model.device,
                    warmup=int(eval_cfg.get("latency_warmup", 3)),
                    runs=int(eval_cfg.get("latency_runs", 20)),
                    latency_batch=latency_batch)
                latency_path.write_text(json.dumps(
                    {"ms_per_image": latency_ms, "latency_batch": latency_batch},
                    indent=2), encoding="utf-8")

            bank_mb = bank.numel() * 4 / 1e6
            result = {
                "trial": searcher.trial_to_json(trial),
                "feature_key": fkey, "bank_key": bkey, "scoring_key": skey,
                "bank_path": str(bank_path), "bank_size": int(bank.shape[0]),
                "total_train_patches": total_patches,
                "memory_bank_size_mb": round(bank_mb, 3),
                "inference_latency_ms": round(latency_ms, 3),
                "image": image_metrics, "pixel": pixel_metrics,
                "image_threshold": image_point, "pixel_threshold": pixel_point,
            }
            results.append(result)
            (artifacts_root / "trials" / f"{skey}.json").write_text(
                json.dumps(result, indent=2, default=str), encoding="utf-8")
            del model
            gc.collect()

    feasible, rejected = model_selector.rank(results, objective, constraints)
    # Intermediate rounds must keep the search moving even when no candidate is
    # feasible yet (e.g. R1/R2 use the weakest default feature, so tight
    # constraints can reject every combo). Pick the best-available -- possibly
    # infeasible -- seed so a later round with stronger features can still run
    # and possibly satisfy the constraints. Only the FINAL round (write_best)
    # is allowed to fail hard if nothing ends up feasible.
    pool = feasible if feasible else rejected
    round_winner = pool[0] if pool else None
    report = {
        "category": category, "experiment": config["experiment"]["name"],
        "report_file": report_name,
        "objective": objective, "constraints": constraints,
        "environment": environment(), "seed": seed,
        "num_trials": len(results), "num_feasible": len(feasible), "num_rejected": len(rejected),
        "trials": feasible + rejected, "winner": round_winner,
        "winner_feasible": bool(feasible),
        "baseline": _load_baseline(category),
    }
    (artifacts_root / report_name).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    if not feasible:
        if write_best:
            raise model_selector.NoFeasibleModelError(
                f"[{category}] no feasible model among {len(results)} trials; "
                f"see {artifacts_root / report_name}"
            )
        print(f"[{category}] WARNING: {report_name} has 0 feasible model under the "
              f"current constraints; using the best-available (infeasible) trial "
              f"as the seed for the next round.")
        return report
    if not write_best:
        return report

    winner = round_winner
    winner_trial = winner["trial"]
    best_dir = artifacts_root / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    winner_bank = torch.load(winner["bank_path"], map_location="cpu", weights_only=True)["bank"]
    winner_model = searcher.build_trial_model(
        {**winner_trial, "layers": tuple(winner_trial["layers"])}, runtime, device_override)
    winner_model.set_memory_bank(winner_bank)
    metadata = {
        "category": category, "model": "anomalib.models.Patchcore",
        "backbone": winner_trial["backbone"], "layers": list(winner_trial["layers"]),
        "num_neighbors": int(winner_trial["num_neighbors"]),
        "coreset_strategy": winner_trial["coreset_sampling"],
        "coreset_sampling_ratio": winner_trial["coreset_sampling_ratio"],
        "image_size": int(winner_trial["image_size"]),
        "memory_bank_size": int(winner["bank_size"]),
        "image_threshold": float(winner["image_threshold"]["threshold"]),
        "pixel_threshold": float(winner["pixel_threshold"]["threshold"]),
        "threshold_selection": {"image": winner["image_threshold"], "pixel": winner["pixel_threshold"]},
        "selection": {"objective": objective, "constraints": constraints,
                      "rank": 1, "feasible_count": len(feasible)},
        "seed": seed,
    }
    torch.save(winner_model.checkpoint_state(metadata), best_dir / "patchcore.pt")
    with (best_dir / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(_yaml_safe(config), handle, sort_keys=False)
    (best_dir / "trial.json").write_text(json.dumps(winner, indent=2, default=str), encoding="utf-8")

    print(f"[{category}] BEST: recall={winner['image']['recall']:.3f} "
          f"precision={winner['image']['precision']:.3f} fpr={winner['image']['false_positive_rate']:.3f} "
          f"auroc={winner['image']['roc_auc']:.3f} pixel_auroc={winner['pixel']['roc_auc']:.3f} "
          f"latency={winner['inference_latency_ms']:.1f}ms bank={winner['bank_size']:,}")
    print(f"[{category}]   trial={winner_trial['backbone']} layers={winner_trial['layers']} "
          f"size={winner_trial['image_size']} {winner_trial['coreset_sampling']} "
          f"bank={winner_trial.get('memory_bank_size')} k={winner_trial['num_neighbors']}")
    print(f"[{category}]   artifacts: {artifacts_root}")
    print(f"[{category}]   next: python scripts/evaluate.py --model {best_dir}")
    return report

def run_category_with_fallback(config: dict, category: str, device_override: str | None = None,
                               **kwargs) -> dict:
    try:
        return run_category(config, category, device_override, **kwargs)
    except model_selector.NoFeasibleModelError:
        # Not a device failure: the category ran to completion but no combo met
        # the constraints. Re-raise so main() reports it once (no CPU re-run).
        raise
    except RuntimeError as error:
        configured = device_override or config["runtime"].get("device", "auto")
        mps_requested = configured == "mps" or (
            configured == "auto" and torch.backends.mps.is_available() and torch.backends.mps.is_built())
        if not mps_requested or not config["runtime"].get("mps_fallback_to_cpu", True):
            raise
        print(f"[{category}] MPS failed ({error}); retrying on CPU.")
        try:
            torch.mps.empty_cache()
        except Exception:
            pass
        gc.collect()
        return run_category(config, category, "cpu", **kwargs)

def _run_category(config: dict, category: str, device_override: str | None, which: str) -> dict:
    rounds = config.get("search", {}).get("rounds")
    if not rounds or which == "grid":
        return run_category_with_fallback(config, category, device_override)
    if which == "all":
        indices = list(range(len(rounds)))
    else:
        idx = int(which) - 1
        if not 0 <= idx < len(rounds):
            raise ValueError(f"--round {which} out of range (1..{len(rounds)})")
        indices = [idx]
    winner = None
    report = None
    for i in indices:
        if i > 0:
            prev = _category_artifacts(config, category) / f"report_round{i}.json"
            if not prev.is_file():
                raise RuntimeError(f"Missing {prev}; run --round {i} (or --round all) first.")
            prev_report = json.loads(prev.read_text(encoding="utf-8"))
            winner = (prev_report.get("winner") or {}).get("trial")
            if winner is None:
                raise RuntimeError(f"Round {i} has no winner; cannot chain to round {i + 1}.")
        trials = searcher.expand_round(rounds[i], winner)
        is_last = (i == indices[-1])
        report = run_category_with_fallback(
            config, category, device_override, trials=trials,
            report_name=f"report_round{i + 1}.json", write_best=is_last)
    assert report is not None
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/auto_search.yaml")
    parser.add_argument("--category", help="comma-separated override for experiment.categories")
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"))
    parser.add_argument("--data", type=Path, help="VisA prepared root; overrides data.root")
    parser.add_argument("--dry-run", action="store_true", help="print the parameter grid and exit")
    parser.add_argument("--round", default=None,
                        help="staged search: 1|2|3|all (needs search.rounds in config); default = full grid")
    args = parser.parse_args()

    config = load_auto_config(args.config)
    if args.data is not None:
        root = args.data.expanduser()
        config["data"]["root"] = root if root.is_absolute() else PROJECT_ROOT / root
    if args.device is not None:
        config["runtime"]["device"] = args.device

    categories = (
        [c.strip() for c in args.category.split(",") if c.strip()]
        if args.category else list(config["experiment"].get("categories", []))
    )
    if not categories:
        parser.error("No categories specified in experiment.categories or --category")

    rounds = config.get("search", {}).get("rounds")
    if rounds:
        print(f"Staged search configured: {len(rounds)} round(s).")
        for i, rnd in enumerate(rounds, 1):
            preview = searcher.expand_round(rnd)
            print(f"  R{i} {rnd.get('name', '')}: {len(preview)} trial(s), "
                  f"{len(searcher.group_by_feature(preview))} feature group(s)")
    else:
        trials = searcher.expand_grid(config["search"])
        groups = searcher.group_by_feature(trials)
        print(f"Grid: {len(trials)} trial(s) across {len(groups)} feature group(s) "
              f"-> backbone runs {len(groups)} time(s) total, not {len(trials)}.")
        for trial in trials:
            print("  ", searcher.trial_to_json(trial))
    if args.dry_run:
        return

    which = args.round or ("all" if rounds else "grid")
    failed: list[str] = []
    for category in categories:
        try:
            _run_category(config, category, args.device, which)
        except model_selector.NoFeasibleModelError as error:
            print(str(error))
            failed.append(category)
        except Exception as error:  # noqa: BLE001 - surface any per-category failure without aborting the rest
            print(f"[{category}] ERROR: {error}")
            failed.append(category)
    if failed:
        print(f"Completed with failures for: {', '.join(failed)}")
        sys.exit(2)

if __name__ == "__main__":
    main()