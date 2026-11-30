"""RQ3 robustness experiments: holiday features and multi-seed training.

Two experiments, both on the exact canonical sample of notebook 09:

1. ``holiday`` — Does the OD-strength gain survive once the model knows about
   public holidays?  Trains M1′, M2′ (reproduction check against the saved
   results), M1′+H and M2′+H with the *same* LightGBM settings as notebook 09,
   and reports the key comparison M1′+H → M2′+H.

2. ``seeds`` — How much does the M1′ → M2′ gain move when training is perturbed?
   With notebook 09's settings (no row/column subsampling) LightGBM is
   essentially deterministic, so changing ``random_state`` alone gives the same
   model. This experiment therefore turns on row bagging (default 0.8 every
   iteration) and retrains each model under several seeds. The same seed is used
   for both models in a pair, so differences are paired. It also scores the
   seed-averaged ensemble of each model with the daily-block bootstrap.

Run from the repository root (``si671-urban`` env)::

    python -m src.forecasting.robustness --experiment holiday
    python -m src.forecasting.robustness --experiment seeds --models m1 m2 --seeds 671 672 673 674 675
    python -m src.forecasting.robustness --experiment seeds --models m1h m2h   # seeds on holiday models
    python -m src.forecasting.robustness --experiment holiday --smoke          # quick pipeline check

Each (model, seed) prediction is cached under ``<out>/preds/`` (git-ignored
parquet), so an interrupted run resumes where it stopped. Use ``--fresh`` to
ignore the cache.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd

from src.forecasting.calendar_features import HOLIDAY_FEATURES, add_holiday_features
from src.forecasting.evaluation import (
    add_errors, compare_subgroups, daily_block_bootstrap, overall_metrics, training_demand_groups,
)
from src.forecasting.panel import (
    DEGREE, FLOW_FLAGS, HHI, START, STRENGTH, TARGET, TEMPORAL, TRAIN_END, Splits, build_splits,
)

warnings.filterwarnings("ignore", message=".*'eval_set' is deprecated.*")

FEATURE_SETS = {
    "m1": TEMPORAL,
    "m2": TEMPORAL + STRENGTH,
    "m3": TEMPORAL + STRENGTH + DEGREE,
    "m4": TEMPORAL + STRENGTH + DEGREE + HHI + FLOW_FLAGS,
    "m1h": TEMPORAL + HOLIDAY_FEATURES,
    "m2h": TEMPORAL + HOLIDAY_FEATURES + STRENGTH,
}
MODEL_NAMES = {
    "m1": "M1 Temporal", "m2": "M2 + OD Strength", "m3": "M3 + Degree", "m4": "M4 + HHI & Flow Flags",
    "m1h": "M1 + Holiday", "m2h": "M2 + Holiday + OD Strength",
    "b0p": "B0 Persistence (lag 1)", "b0d": "B0 Daily Naive (lag 24)", "b0w": "B0 Weekly Naive (lag 168)",
}
# Identical to notebook 09 / experiment_manifest.json.
BASE_PARAMS = dict(objective="poisson", metric="l1", learning_rate=0.05, num_leaves=31,
                   min_child_samples=20, random_state=671, verbosity=-1)
AIRPORTS = {1: "Newark Airport (EWR)", 132: "JFK Airport", 138: "LaGuardia Airport"}
SAVED_RQ3 = Path("results/forecasting/final_rq3_rq4/rq3_metrics.csv")

HOLIDAY_PAIRS = [("m1", "m2"), ("m1", "m1h"), ("m1h", "m2h"), ("m2", "m2h")]


# --------------------------------------------------------------------------- training

def _default_model_factory(**params):
    import lightgbm as lgb
    return lgb.LGBMRegressor(**params)


def fit_predict(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, cols: list[str],
                params: dict, max_rounds: int, early_stopping: int,
                model_factory: Callable = _default_model_factory) -> dict:
    """Fit one Poisson LightGBM with early stopping on Validation; predict Validation and Test."""
    import lightgbm as lgb
    model = model_factory(n_estimators=max_rounds, **params)
    model.fit(train[cols], train[TARGET], eval_set=[(val[cols], val[TARGET])], eval_metric="l1",
              categorical_feature=["zone_id"],
              callbacks=[lgb.early_stopping(early_stopping, first_metric_only=True, verbose=False),
                         lgb.log_evaluation(0)])
    best = int(getattr(model, "best_iteration_", None) or max_rounds)
    preds = {}
    for name, src in [("val", val), ("test", test)]:
        p = np.asarray(model.predict(src[cols], num_iteration=best), dtype=float)
        if not (np.isfinite(p).all() and (p >= 0).all()):
            raise ValueError("Invalid predictions")
        preds[name] = p
    imp = pd.DataFrame({"feature": cols, "gain": model.booster_.feature_importance("gain")})
    return {"val": preds["val"], "test": preds["test"], "best_iteration": best,
            "hit_round_cap": best >= max_rounds - early_stopping, "importance": imp}


class Runner:
    """Trains (model, seed) combinations once and caches their predictions."""

    def __init__(self, splits: Splits, out: Path, max_rounds: int, early_stopping: int,
                 threads: int, fresh: bool = False, model_factory: Callable = _default_model_factory):
        self.s, self.out = splits, out
        self.max_rounds, self.early_stopping, self.threads = max_rounds, early_stopping, threads
        self.fresh, self.model_factory = fresh, model_factory
        (out / "preds").mkdir(parents=True, exist_ok=True)
        self.fit_log: list[dict] = []
        self.importances: list[pd.DataFrame] = []

    def run(self, code: str, seed: int, extra_params: dict | None = None, tag: str = "") -> dict:
        cache = self.out / "preds" / f"{code}_seed{seed}{tag}.parquet"
        meta_path = cache.with_suffix(".json")
        if cache.is_file() and meta_path.is_file() and not self.fresh:
            p = pd.read_parquet(cache)
            meta = json.loads(meta_path.read_text())
            print(f"  [cache] {code} seed={seed}{tag}", flush=True)
            return {"val": p.loc[p.split == "val", "pred"].to_numpy(),
                    "test": p.loc[p.split == "test", "pred"].to_numpy(), **meta}
        params = {**BASE_PARAMS, "random_state": seed, "n_jobs": self.threads, **(extra_params or {})}
        print(f"  [fit] {MODEL_NAMES[code]} seed={seed}{tag} ({len(FEATURE_SETS[code])} features)", flush=True)
        t0 = perf_counter()
        r = fit_predict(self.s.train, self.s.val, self.s.test, FEATURE_SETS[code], params,
                        self.max_rounds, self.early_stopping, self.model_factory)
        secs = round(perf_counter() - t0, 1)
        print(f"        best_iteration={r['best_iteration']} | {secs}s", flush=True)
        meta = {"best_iteration": r["best_iteration"], "hit_round_cap": bool(r["hit_round_cap"]), "seconds": secs}
        pd.DataFrame({"split": ["val"] * len(r["val"]) + ["test"] * len(r["test"]),
                      "pred": np.concatenate([r["val"], r["test"]])}).to_parquet(cache, index=False)
        meta_path.write_text(json.dumps(meta))
        self.fit_log.append({"code": code, "seed": seed, "tag": tag, **meta})
        self.importances.append(r["importance"].assign(code=code, seed=seed))
        if r["hit_round_cap"]:
            warnings.warn(f"{code} seed={seed} reached the boosting cap; raise --max-rounds before reporting.")
        return {**r, **meta}


# --------------------------------------------------------------------------- evaluation helpers

def base_frames(s: Splits) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = ["zone_id", "pickup_hour", TARGET]
    frames = []
    for src in (s.val, s.test):
        f = src[key].copy().reset_index(drop=True)
        f["zone_id"] = f["zone_id"].astype(int)
        f["pred_b0p"] = src["lag_1"].to_numpy(dtype=float)
        f["pred_b0d"] = src["lag_24"].to_numpy(dtype=float)
        f["pred_b0w"] = src["lag_168"].to_numpy(dtype=float)
        frames.append(f)
    return frames[0], frames[1]


def attach_eval_labels(frame: pd.DataFrame, s: Splits) -> pd.DataFrame:
    """Demand tertiles (training period), borough, month, holiday-affected day flag, airport flag."""
    train_counts = (s.full_year_panel.loc[s.full_year_panel["pickup_hour"] < TRAIN_END]
                    .groupby("zone_id")[TARGET].sum().reindex(s.forecast_zone_ids, fill_value=0))
    n_train_hours = len(pd.date_range(START, TRAIN_END, freq="h", inclusive="left"))
    demand = training_demand_groups(train_counts, n_train_hours)[["zone_id", "demand_group"]]
    zl = s.zone_lookup.rename(columns={"LocationID": "zone_id"})[["zone_id", "Borough", "Zone"]]
    out = frame.merge(demand, on="zone_id", how="left").merge(zl, on="zone_id", how="left")
    assert len(out) == len(frame)
    out["month"] = out["pickup_hour"].dt.strftime("%Y-%m")
    h = add_holiday_features(out[["pickup_hour"]])
    affected = h[["is_holiday", "is_holiday_eve", "is_day_after_holiday",
                  "lag24_is_holiday", "lag168_is_holiday"]].any(axis=1)
    out["holiday_period"] = np.where(affected, "Holiday-affected", "Regular")
    out["airport"] = out["zone_id"].map(AIRPORTS).fillna("Non-airport")
    return out


def overall_table(pred_val, pred_test, codes) -> pd.DataFrame:
    return pd.concat([overall_metrics(pred_val, codes, MODEL_NAMES, "Validation"),
                      overall_metrics(pred_test, codes, MODEL_NAMES, "Test")], ignore_index=True)


def check_reproduction(metrics: pd.DataFrame, tol: float = 2e-3) -> pd.DataFrame | None:
    if not SAVED_RQ3.is_file():
        return None
    saved = pd.read_csv(SAVED_RQ3)[["split", "code", "MAE"]].rename(columns={"MAE": "saved_MAE"})
    m = metrics[["split", "code", "MAE"]].merge(saved, on=["split", "code"], how="inner")
    m["abs_diff"] = (m["MAE"] - m["saved_MAE"]).abs()
    m["reproduced"] = m["abs_diff"] < tol
    if not m["reproduced"].all():
        warnings.warn("Retrained M1/M2 do not match the saved notebook-09 MAE. "
                      "Check data inputs and library versions before interpreting the holiday results.")
    return m


# --------------------------------------------------------------------------- experiments

def run_holiday(runner: Runner, s: Splits, out: Path, n_boot: int, models: list[str]) -> None:
    pred_val, pred_test = base_frames(s)
    for code in models:
        r = runner.run(code, BASE_PARAMS["random_state"])
        pred_val[f"pred_{code}"], pred_test[f"pred_{code}"] = r["val"], r["test"]
    baselines = ["b0p", "b0d", "b0w"]
    for f in (pred_val, pred_test):
        add_errors(f, models + baselines)
    pred_val, pred_test = attach_eval_labels(pred_val, s), attach_eval_labels(pred_test, s)

    metrics = overall_table(pred_val, pred_test, models)
    metrics.to_csv(out / "holiday_metrics.csv", index=False)
    overall_table(pred_val, pred_test, baselines)[["split", "code", "model", "MAE", "RMSE"]] \
        .to_csv(out / "holiday_baselines.csv", index=False)
    repro = check_reproduction(metrics)
    if repro is not None:
        repro.to_csv(out / "holiday_reproduction_check.csv", index=False)

    pairs = [(a, b) for a, b in HOLIDAY_PAIRS if a in models and b in models]
    boot = pd.concat([daily_block_bootstrap(pred_test, a, b, n_boot=n_boot, seed=671) for a, b in pairs],
                     ignore_index=True)
    boot.to_csv(out / "holiday_test_bootstrap.csv", index=False)

    sub = []
    for g in ["month", "holiday_period", "airport", "demand_group", "Borough"]:
        for a, b in pairs:
            sub.append(compare_subgroups(pred_test, g, a, b).rename(columns={g: "group"}).assign(grouping=g))
    subgroups = pd.concat(sub, ignore_index=True)
    subgroups.to_csv(out / "holiday_test_subgroups.csv", index=False)

    if runner.importances:
        pd.concat(runner.importances, ignore_index=True).to_csv(out / "holiday_feature_importance.csv", index=False)
    write_holiday_summary(out, metrics, boot, subgroups, repro)


def run_seeds(runner: Runner, s: Splits, out: Path, n_boot: int, models: list[str], seeds: list[int],
              bagging_fraction: float, feature_fraction: float) -> None:
    extra = {"subsample": bagging_fraction, "subsample_freq": 1, "colsample_bytree": feature_fraction}
    tag = f"_bag{bagging_fraction:g}_col{feature_fraction:g}"
    pairs = [(a, b) for a, b in [("m1", "m2"), ("m2", "m3"), ("m3", "m4"), ("m1h", "m2h"), ("m1", "m1h")]
             if a in models and b in models]
    pred_val, pred_test = base_frames(s)
    rows, preds_test = [], {c: [] for c in models}
    for seed in seeds:
        pv, pt = pred_val.copy(), pred_test.copy()
        for code in models:
            r = runner.run(code, seed, extra, tag)
            pv[f"pred_{code}"], pt[f"pred_{code}"] = r["val"], r["test"]
            preds_test[code].append(r["test"])
            rows.append({"seed": seed, "code": code, "best_iteration": r["best_iteration"]})
        for f in (pv, pt):
            add_errors(f, models)
        for split, f in [("Validation", pv), ("Test", pt)]:
            for code in models:
                rows.append({"seed": seed, "code": code, "split": split,
                             "MAE": float(f[f"ae_{code}"].mean()), "RMSE": float(np.sqrt(f[f"se_{code}"].mean()))})
    runs = (pd.DataFrame([r for r in rows if "split" in r])
            .merge(pd.DataFrame([r for r in rows if "split" not in r]), on=["seed", "code"]))
    runs["model"] = runs["code"].map(MODEL_NAMES)
    runs.to_csv(out / "seed_runs.csv", index=False)

    diffs = []
    for a, b in pairs:
        wide = runs.pivot_table(index=["split", "seed"], columns="code", values="MAE").reset_index()
        wide["comparison"] = f"{a.upper()}->{b.upper()}"
        wide["abs_MAE_reduction"] = wide[a] - wide[b]
        wide["relative_MAE_reduction_pct"] = 100 * wide["abs_MAE_reduction"] / wide[a]
        diffs.append(wide[["comparison", "split", "seed", "abs_MAE_reduction", "relative_MAE_reduction_pct"]])
    diffs = pd.concat(diffs, ignore_index=True)
    diffs.to_csv(out / "seed_pair_diffs.csv", index=False)
    summary = (diffs.groupby(["comparison", "split"])["abs_MAE_reduction"]
               .agg(n_seeds="size", mean="mean", sd="std", min="min", max="max",
                    n_positive=lambda x: int((x > 0).sum()))
               .reset_index())
    model_sd = (runs.groupby(["split", "code"])["MAE"].agg(mean_MAE="mean", sd_MAE="std").reset_index())
    summary.to_csv(out / "seed_summary.csv", index=False)
    model_sd.to_csv(out / "seed_model_spread.csv", index=False)

    ens = pred_test.copy()
    for code in models:
        ens[f"pred_{code}"] = np.mean(preds_test[code], axis=0)
    add_errors(ens, models)
    ens_metrics = overall_metrics(ens, models, MODEL_NAMES, "Test (seed ensemble)")
    ens_metrics.to_csv(out / "seed_ensemble_metrics.csv", index=False)
    ens_boot = pd.concat([daily_block_bootstrap(ens, a, b, n_boot=n_boot, seed=671) for a, b in pairs],
                         ignore_index=True)
    ens_boot.to_csv(out / "seed_ensemble_bootstrap.csv", index=False)
    write_seed_summary(out, summary, model_sd, ens_metrics, ens_boot, seeds, bagging_fraction, feature_fraction)


# --------------------------------------------------------------------------- summaries

def _md(df: pd.DataFrame) -> str:
    """Markdown table without the optional ``tabulate`` dependency."""
    cols = [str(c) for c in df.columns]
    rows = [["" if pd.isna(v) else (f"{v:.5g}" if isinstance(v, float) else str(v)) for v in r]
            for r in df.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


def _fmt_boot(b: pd.DataFrame) -> list[str]:
    return [f"- {r.comparison}: gain {r.observed_abs_MAE_reduction:+.4f}, 95% CI "
            f"[{r['ci_lower_2.5pct']:+.4f}, {r['ci_upper_97.5pct']:+.4f}], P(gain>0) = {r.fraction_positive:.3f}"
            for _, r in b.loc[b["group"] == "ALL"].iterrows()]


def write_holiday_summary(out, metrics, boot, subgroups, repro) -> None:
    t = metrics.loc[metrics.split == "Test"]
    lines = ["# Holiday-feature robustness check (Test, Nov–Dec 2025)", ""]
    lines += [f"- {r.model}: MAE {r.MAE:.4f}, RMSE {r.RMSE:.4f}" for _, r in t.iterrows()]
    lines += ["", "Paired daily-block bootstrap (positive = second model better):"] + _fmt_boot(boot)
    key = boot.loc[(boot.group == "ALL") & (boot.comparison == "M1H->M2H")]
    if len(key):
        k = key.iloc[0]
        verdict = ("survives" if k["ci_lower_2.5pct"] > 0 else "is no longer distinguishable from zero")
        lines += ["", f"**Key result:** with holiday features in both models, the OD-strength gain {verdict}."]
    hp = subgroups.loc[subgroups.grouping == "holiday_period",
                       ["comparison", "group", "n", "abs_MAE_reduction", "relative_MAE_reduction_pct"]]
    lines += ["", "By holiday-affected vs regular Test days:", "", _md(hp.round(4))]
    ap = subgroups.loc[subgroups.grouping == "airport",
                       ["comparison", "group", "n", "old_MAE", "new_MAE", "abs_MAE_reduction"]]
    lines += ["", "Airports:", "", _md(ap.round(4))]
    if repro is not None:
        lines += ["", "Reproduction of notebook-09 MAE:", "", _md(repro.round(5))]
    (out / "holiday_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def write_seed_summary(out, summary, model_sd, ens_metrics, ens_boot, seeds, bag, col) -> None:
    lines = ["# Multi-seed robustness check", "",
             f"Seeds: {seeds}; row bagging {bag:g} every iteration; column fraction {col:g}. "
             "Same seed for both models in each pair.", "",
             "Per-seed paired MAE reduction:", "", _md(summary.round(5)), "",
             "Between-seed spread of each model's MAE:", "", _md(model_sd.round(5)), "",
             "Seed-averaged ensemble (Test):", "",
             _md(ens_metrics[["model", "MAE", "RMSE", "MAE_reduction_vs_prev_pct"]].round(5)),
             "", "Ensemble daily-block bootstrap:"] + _fmt_boot(ens_boot)
    (out / "seed_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# --------------------------------------------------------------------------- CLI

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", choices=["holiday", "seeds"], required=True)
    p.add_argument("--models", nargs="+", default=None, choices=list(FEATURE_SETS))
    p.add_argument("--seeds", nargs="+", type=int, default=[671, 672, 673, 674, 675])
    p.add_argument("--bagging-fraction", type=float, default=0.8)
    p.add_argument("--feature-fraction", type=float, default=1.0)
    p.add_argument("--max-rounds", type=int, default=20_000)
    p.add_argument("--early-stopping", type=int, default=200)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("results/forecasting/robustness"))
    p.add_argument("--smoke", action="store_true", help="300 rounds, 2 seeds; never report these numbers")
    p.add_argument("--fresh", action="store_true", help="ignore cached predictions")
    return p.parse_args(argv)


def main(argv=None, splits: Splits | None = None, model_factory: Callable = _default_model_factory) -> Path:
    a = parse_args(argv)
    if a.smoke:
        a.max_rounds, a.early_stopping, a.n_boot, a.seeds = 300, 30, 200, a.seeds[:2]
        a.out = a.out / "smoke"
    a.out.mkdir(parents=True, exist_ok=True)
    root = Path.cwd()
    if splits is None:
        print("Building canonical sample (same rows as notebook 09)...", flush=True)
        splits = build_splits(root)
    for d in (splits.train, splits.val, splits.test):
        h = add_holiday_features(d[["pickup_hour"]])
        for c in HOLIDAY_FEATURES:
            d[c] = h[c].to_numpy()
    print({"Train": len(splits.train), "Validation": len(splits.val), "Test": len(splits.test)})
    runner = Runner(splits, a.out, a.max_rounds, a.early_stopping, a.threads, a.fresh, model_factory)
    if a.experiment == "holiday":
        run_holiday(runner, splits, a.out, a.n_boot, a.models or ["m1", "m2", "m1h", "m2h"])
    else:
        run_seeds(runner, splits, a.out, a.n_boot, a.models or ["m1", "m2"], a.seeds,
                  a.bagging_fraction, a.feature_fraction)
    if runner.fit_log:
        out_log = a.out / f"{a.experiment}_fit_log.csv"
        new = pd.DataFrame(runner.fit_log)
        if out_log.is_file():
            new = pd.concat([pd.read_csv(out_log), new], ignore_index=True)
        new.to_csv(out_log, index=False)
    manifest = {"experiment": a.experiment, "argv": sys.argv[1:] if argv is None else argv,
                "base_params": BASE_PARAMS, "max_rounds": a.max_rounds, "early_stopping": a.early_stopping,
                "feature_sets": {k: FEATURE_SETS[k] for k in (a.models or FEATURE_SETS)}, "smoke": a.smoke}
    (a.out / f"{a.experiment}_manifest.json").write_text(json.dumps(manifest, indent=2))
    return a.out


if __name__ == "__main__":
    main()
