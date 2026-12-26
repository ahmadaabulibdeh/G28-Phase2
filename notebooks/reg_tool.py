import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from common_simple import make_preprocessor, reg_metrics, N_FOLDS

FIG_DIR = Path("figures")
RES_DIR = Path("results")
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=0.9)


def fold_splits(folds):
    folds = np.asarray(folds)
    return [(np.where(folds != k)[0], np.where(folds == k)[0]) for k in range(N_FOLDS)]


def make_pipe(model, num_cols, cat_cols, scale="standard", min_freq=0.01):
    return Pipeline([
        ("prep", make_preprocessor(num_cols, cat_cols, scale, min_freq)),
        ("model", model),
    ])


def cv_eval(model, X, y, splits, num_cols, cat_cols, scale="standard", min_freq=0.01):
    y = np.asarray(y, dtype=float)
    oof = np.zeros(len(y))
    out = {"val_mae": [], "train_mae": [], "fit_time": [], "pred_time": [], "warnings": []}
    for tr, va in splits:
        pipe = make_pipe(clone(model), num_cols, cat_cols, scale, min_freq)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t0 = time.time()
            pipe.fit(X.iloc[tr], y[tr])
            out["fit_time"].append(time.time() - t0)
            t0 = time.time()
            pred = pipe.predict(X.iloc[va])
            out["pred_time"].append(time.time() - t0)
        out["warnings"].extend(w.category.__name__ for w in caught)
        oof[va] = pred
        out["val_mae"].append(np.abs(y[va] - pred).mean())
        out["train_mae"].append(np.abs(y[tr] - pipe.predict(X.iloc[tr])).mean())
    out["oof"] = oof
    out["n_features"] = len(pipe.named_steps["prep"].get_feature_names_out())
    out["metrics"] = reg_metrics(y, oof)
    return out


def summarize(name, res, kind="tuned"):
    m = res["metrics"]
    val_mean = np.mean(res["val_mae"])
    train_mean = np.mean(res["train_mae"])
    return {
        "model": name,
        "kind": kind,
        "MAE_mean": val_mean,
        "MAE_std": np.std(res["val_mae"], ddof=1),
        "train_MAE": train_mean,
        "gap": val_mean - train_mean,
        "RMSE": m["RMSE"],
        "R2": m["R2"],
        "MedAE": m["MedAE"],
        "neg_preds": m["negative_preds"],
        "fit_s": np.mean(res["fit_time"]),
        "pred_s": np.mean(res["pred_time"]),
        "n_features": res["n_features"],
        "n_warnings": len(res["warnings"]),
        "warning_types": ",".join(sorted(set(res["warnings"]))) or "-",
    }


WARN_LOG = []


def run_grid(name, model, grid, X, y, splits, num_cols, cat_cols, scale="standard",
             n_jobs=1, min_freq=0.01):
    pipe = make_pipe(model, num_cols, cat_cols, scale, min_freq)
    param_grid = {f"model__{k}": v for k, v in grid.items()}
    gs = GridSearchCV(
        pipe,
        param_grid,
        scoring="neg_mean_absolute_error",
        cv=splits,
        return_train_score=True,
        n_jobs=n_jobs,
        error_score=np.nan,
        refit=False,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.time()
        gs.fit(X, np.asarray(y, dtype=float))
        total = time.time() - t0
    for w in caught:
        WARN_LOG.append({"family": name, "category": w.category.__name__, "message": str(w.message)[:120]})
    table = grid_table(gs)
    table.insert(0, "family", name)
    table.to_csv(RES_DIR / f"cv_results_{name}.csv", index=False)
    n_failed = int(table["val_mae_mean"].isna().sum())
    best = table.sort_values("val_mae_mean").iloc[0]
    params = {}
    for k in grid:
        v = best[k]
        if isinstance(v, float) and np.isnan(v):
            params[k] = None
        elif hasattr(v, "item"):
            params[k] = v.item()
        else:
            params[k] = v
    note = "" if n_jobs == 1 else " (warnings from parallel workers are not captured here)"
    print(
        f"[{name}] {len(table)} configs, {n_failed} failed, {len(caught)} warnings{note}, "
        f"{total:.0f}s | best val MAE = {best['val_mae_mean']:.3f} (train {best['train_mae_mean']:.3f}) | {params}"
    )
    return table, params


def grid_table(gs):
    r = pd.DataFrame(gs.cv_results_)
    t = r[[c for c in r.columns if c.startswith("param_")]].copy()
    t.columns = [c.replace("param_model__", "") for c in t.columns]
    for k in range(N_FOLDS):
        t[f"val_mae_f{k}"] = -r[f"split{k}_test_score"]
    t["val_mae_mean"] = -r["mean_test_score"]
    t["val_mae_std"] = r["std_test_score"]
    t["train_mae_mean"] = -r["mean_train_score"]
    t["gap"] = t["val_mae_mean"] - t["train_mae_mean"]
    t["fit_time"] = r["mean_fit_time"]
    t["score_time"] = r["mean_score_time"]
    t["rank"] = r["rank_test_score"]
    return t


def save_fig(fig, name, caption):
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", dpi=110, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"{name}: {caption}\n")


def feature_names(pipe):
    return list(pipe.named_steps["prep"].get_feature_names_out())


def add_to_leaderboard(name, default_model, tuned_model, X, y, splits, num_cols, cat_cols,
                       scale, leader, oof, min_freq=0.01):
    r0 = cv_eval(default_model, X, y, splits, num_cols, cat_cols, scale, min_freq)
    r1 = cv_eval(tuned_model, X, y, splits, num_cols, cat_cols, scale, min_freq)
    leader.append(summarize(name, r0, kind="untuned"))
    leader.append(summarize(name, r1, kind="tuned"))
    oof[f"{name}_untuned"] = r0["oof"]
    oof[f"{name}_tuned"] = r1["oof"]
    val_m = np.mean(r1["val_mae"])
    tr_m = np.mean(r1["train_mae"])
    print(
        f"[{name}] untuned MAE = {np.mean(r0['val_mae']):.3f} | tuned MAE = {val_m:.3f} "
        f"(train {tr_m:.3f}, gap {val_m - tr_m:.3f}) | "
        f"fit {np.mean(r1['fit_time']):.2f}s | {r1['n_features']} features | warnings: {len(r1['warnings'])}"
    )
    return r1


def build_model(name, best):
    from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.svm import LinearSVR, SVR
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.ensemble import (
        RandomForestRegressor,
        BaggingRegressor,
        GradientBoostingRegressor,
        AdaBoostRegressor,
    )

    cfg = best[name]
    kw = {
        **{k: v for k, v in cfg.get("fixed", {}).items() if k != "base"},
        **cfg["params"],
    }
    estimators = {
        "KNN": lambda: KNeighborsRegressor(**kw),
        "OLS": lambda: LinearRegression(),
        "Ridge": lambda: Ridge(**kw),
        "Lasso": lambda: Lasso(**kw),
        "ElasticNet": lambda: ElasticNet(**kw),
        "LinearSVR": lambda: LinearSVR(**kw),
        "SVR_rbf": lambda: SVR(**kw),
        "SVR_poly": lambda: SVR(**kw),
        "DecisionTree": lambda: DecisionTreeRegressor(**kw),
        "RandomForest": lambda: RandomForestRegressor(n_jobs=2, **kw),
        "Bagging": lambda: BaggingRegressor(estimator=DecisionTreeRegressor(min_samples_leaf=3), **kw),
        "GradientBoosting": lambda: GradientBoostingRegressor(**kw),
        "AdaBoost": lambda: AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=4), **kw),
    }
    if name not in estimators:
        raise ValueError(name)
    return estimators[name]()
```[cite: 2]