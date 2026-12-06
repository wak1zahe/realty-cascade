"""Каскад моделей стоимости недвижимости: King County House Sales (Kaggle).

Запуск:
    python Cascade_KingCountyHouses.py --data data/kc_house_data.csv

Каскад:
 ступень 1 - сегментатор: по классу постройки (grade), берегу воды и виду дом относится к одному из
             4 сегментов (эконом, стандарт, выше среднего, премиум);
 ступень 2 - эксперт сегмента: для каждого сегмента из 11 вариантов выбирается модель (или ансамбль),
             у которой меньше всего ошибка (MAPE) на кросс-валидации именно в этом сегменте.

Варианты для эксперта строятся из трёх видов градиентного бустинга по-разному обученных:
 l2   - log(цены), квадратичная ошибка (обычная модель);
 abs  - log(цены), абсолютная ошибка (медиана, устойчива к выбросам);
 ppsf - log(цены за кв. фут), затем умножается на площадь;
каждый - общий (_global), со взвешиванием своего сегмента x3 (_w<сегмент>), плюс локальные модели,
обученные только на сегменте (бустинг и Ridge), плюс ансамбли (среднее нескольких моделей).

Результат: models/cascade.joblib (всё, что нужно приложению), таблицы и графики в results/.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cascade import INPUTS, SEGMENTS, base_predict, features, predict, segment, zip_table


def parse_args():
    p = argparse.ArgumentParser(description="Обучение каскада моделей стоимости жилья")
    p.add_argument("--data", default="data/kc_house_data.csv")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results")
    p.add_argument("--no-show", action="store_true", help="не открывать окна графиков")
    return p.parse_args()


def hgb(loss, seed):
    return HistGradientBoostingRegressor(loss=loss, max_iter=600, learning_rate=0.05, random_state=seed)


def fit_bases(X, y_log, liv, seg, needed, seed):
    """Обучает базовые модели по именам. y_log = log(цены)."""
    models = {}
    for name in needed:
        kind, scope = name.split("_", 1)
        if kind == "ridge":                                   # ridge_local<s>
            s = int(scope[-1])
            m = seg == s
            models[name] = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12))).fit(X[m], y_log[m])
            continue
        target = y_log - np.log(liv) if kind == "ppsf" else y_log
        est = hgb("absolute_error" if kind == "abs" else "squared_error", seed)
        if scope == "global":
            models[name] = est.fit(X, target)
        elif scope.startswith("w"):                           # вес x3 своему сегменту
            s = int(scope[1:])
            models[name] = est.fit(X, target, sample_weight=np.where(seg == s, 3.0, 1.0))
        elif scope.startswith("local"):                        # только свой сегмент
            s = int(scope[5:])
            m = seg == s
            models[name] = est.fit(X[m], target[m])
    return models


def candidates(s):
    """Варианты эксперта для сегмента s: имя -> список базовых моделей (прогноз - их среднее)."""
    return {
        "общая модель (l2_global)": ["l2_global"],
        "общая медианная (abs_global)": ["abs_global"],
        "общая по цене кв. фута (ppsf_global)": ["ppsf_global"],
        "взвешенная l2": [f"l2_w{s}"],
        "взвешенная медианная": [f"abs_w{s}"],
        "взвешенная по цене кв. фута": [f"ppsf_w{s}"],
        "локальный бустинг": [f"l2_local{s}"],
        "локальная Ridge": [f"ridge_local{s}"],
        "ансамбль общих l2+abs": ["l2_global", "abs_global"],
        "ансамбль общих l2+abs+ppsf": ["l2_global", "abs_global", "ppsf_global"],
        "ансамбль взвешенных l2+abs+ppsf": [f"l2_w{s}", f"abs_w{s}", f"ppsf_w{s}"],
    }


def scores(y, p):
    ape = np.abs(p - y) / y
    return {"MAPE_%": 100 * ape.mean(), "MedAPE_%": 100 * np.median(ape), "within_10%": 100 * (ape <= 0.10).mean(),
            "MAE_$": mean_absolute_error(y, p), "R2": r2_score(y, p), "n": len(y)}


def main():
    a = parse_args()
    t0 = time.time()
    out, mdir = Path(a.out), Path("models")
    out.mkdir(exist_ok=True)
    mdir.mkdir(exist_ok=True)

    df = pd.read_csv(a.data)
    df["zipcode"] = df["zipcode"].astype(int)
    train, test = train_test_split(df, test_size=a.test_size, random_state=a.seed,
                                   stratify=pd.qcut(df["price"], 10, labels=False))
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    print(f"данные: {len(df)} продаж, цены ${df.price.min():,.0f} - ${df.price.max():,.0f}, медиана ${df.price.median():,.0f}")
    print(f"обучение {len(train)}, тест {len(test)}")

    seg_tr, seg_te = segment(train), segment(test)
    prof = pd.DataFrame([{"segment": s, "name": SEGMENTS[s][0], "rule": SEGMENTS[s][1],
                          "train": int((seg_tr == s).sum()), "test": int((seg_te == s).sum()),
                          "price_median": float(train.price[seg_tr == s].median()),
                          "price_q10": float(train.price[seg_tr == s].quantile(0.1)),
                          "price_q90": float(train.price[seg_tr == s].quantile(0.9)),
                          "sqft_median": float(train.sqft_living[seg_tr == s].median())} for s in SEGMENTS])
    prof.to_csv(out / "segments.csv", index=False)
    print("\nсегменты:\n" + prof.round(0).to_string(index=False))

    all_bases = sorted({b for s in SEGMENTS for c in candidates(s).values() for b in c})

    # --- кросс-валидация: ошибка каждого варианта эксперта внутри каждого сегмента
    kf = KFold(a.folds, shuffle=True, random_state=a.seed)
    oof = {b: np.zeros(len(train)) for b in all_bases}
    for k, (i_tr, i_va) in enumerate(kf.split(train), 1):
        part = train.iloc[i_tr]
        zips = zip_table(part)                                   # справочник индексов - только по своей части
        Xp, Xv = features(part, zips), features(train.iloc[i_va], zips)
        ms = fit_bases(Xp, np.log(part.price.values), part.sqft_living.values, seg_tr[i_tr], all_bases, a.seed)
        for b, m in ms.items():
            oof[b][i_va] = base_predict(b, m, Xv)
        print(f"фолд {k}/{a.folds} готов ({time.time() - t0:.0f} с)", flush=True)

    y = train.price.values
    cv_rows, experts = [], {}
    for s in SEGMENTS:
        m = seg_tr == s
        for cname, members in candidates(s).items():
            p = np.mean([oof[b][m] for b in members], axis=0)
            cv_rows.append({"segment": s, "name": SEGMENTS[s][0], "candidate": cname, "members": "+".join(members),
                            **scores(y[m], p)})
        seg_cv = pd.DataFrame([r for r in cv_rows if r["segment"] == s]).sort_values("MAPE_%")
        best = seg_cv.iloc[0]
        base_mape = seg_cv.loc[seg_cv.candidate == "общая модель (l2_global)", "MAPE_%"].iloc[0]
        experts[s] = {"name": SEGMENTS[s][0], "rule": SEGMENTS[s][1], "candidate": best["candidate"],
                      "members": best["members"].split("+"), "cv_mape": round(float(best["MAPE_%"]), 3),
                      "cv_mape_global": round(float(base_mape), 3), "cv_within_10": round(float(best["within_10%"]), 2)}
    cv = pd.DataFrame(cv_rows)
    cv.round(4).to_csv(out / "cv_candidates.csv", index=False)

    # --- финальное обучение нужных моделей на всей обучающей выборке
    zips = zip_table(train)
    Xtr = features(train, zips)
    needed = sorted({"l2_global"} | {b for e in experts.values() for b in e["members"]})
    models = fit_bases(Xtr, np.log(train.price.values), train.sqft_living.values, seg_tr, needed, a.seed)
    casc = {"zips": zips, "models": models, "experts": experts, "segments": SEGMENTS, "inputs": INPUTS,
            "versions": {"sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
            "zip_list": sorted(zips.index.tolist()),
            "input_ranges": {c: [float(df[c].min()), float(df[c].max()), float(df[c].median())] for c in INPUTS if c != "zipcode"}}

    # --- тест: каскад против одной общей модели
    p_cas, seg_t, _, p_glob = predict(casc, test, details=True)
    yt = test.price.values
    rows = []
    for s in list(SEGMENTS) + ["all"]:
        m = np.ones(len(yt), bool) if s == "all" else seg_t == s
        nm = "все" if s == "all" else SEGMENTS[s][0]
        rows.append({"segment": nm, "model": "одна общая модель", **scores(yt[m], p_glob[m])})
        rows.append({"segment": nm, "model": "каскад", **scores(yt[m], p_cas[m])})
    test_tab = pd.DataFrame(rows)
    test_tab.round(3).to_csv(out / "test_comparison.csv", index=False)
    casc["test"] = test_tab.round(4).to_dict("records")
    joblib.dump(casc, mdir / "cascade.joblib", compress=3)
    with open(mdir / "cascade_summary.json", "w", encoding="utf-8") as f:
        json.dump({"experts": experts, "versions": casc["versions"], "models": needed}, f, ensure_ascii=False, indent=2)
    pd.DataFrame({"id": test.id, "segment": seg_t, "price": yt, "cascade": p_cas.round(0),
                  "global": p_glob.round(0)}).to_csv(out / "test_predictions.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nкросс-валидация, MAPE % по сегментам (строки - варианты эксперта):")
    print(cv.pivot_table(index="candidate", columns="name", values="MAPE_%").round(2)
          [[SEGMENTS[s][0] for s in SEGMENTS]].to_string())
    print("\nвыбранные эксперты:")
    for s, e in experts.items():
        print(f"  {s} {e['name']:9s} -> {e['candidate']:34s} [{'+'.join(e['members'])}]  CV MAPE {e['cv_mape']:.2f} % "
              f"(общая модель {e['cv_mape_global']:.2f} %)")
    print("\nтест (каскад против одной общей модели):\n" + test_tab.round(3).to_string(index=False))

    # --- графики
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    names = [SEGMENTS[s][0] for s in SEGMENTS] + ["все"]
    g = test_tab[test_tab.model == "одна общая модель"].set_index("segment").loc[names, "MAPE_%"]
    c = test_tab[test_tab.model == "каскад"].set_index("segment").loc[names, "MAPE_%"]
    x = np.arange(len(names))
    ax[0].bar(x - 0.2, g.values, 0.4, label="one global model", color="#9aa5b1")
    ax[0].bar(x + 0.2, c.values, 0.4, label="cascade", color="#2f7d6d")
    for i in range(len(names)):
        ax[0].text(x[i] - 0.2, g.values[i] + 0.2, f"{g.values[i]:.1f}", ha="center", fontsize=8)
        ax[0].text(x[i] + 0.2, c.values[i] + 0.2, f"{c.values[i]:.1f}", ha="center", fontsize=8)
    ax[0].set_xticks(x, names)
    ax[0].set_ylabel("MAPE on test, %")
    ax[0].set_title("Test error by segment")
    ax[0].legend()
    cols = ["#c0392b", "#7f8c8d", "#2980b9", "#8e44ad"]
    for s in SEGMENTS:
        m = seg_t == s
        ax[1].scatter(yt[m], p_cas[m], s=5, alpha=0.4, color=cols[s], label=SEGMENTS[s][0])
    lim = [yt.min() * 0.8, yt.max() * 1.2]
    ax[1].plot(lim, lim, "k--", lw=1)
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("actual price, $")
    ax[1].set_ylabel("cascade prediction, $")
    ax[1].set_title("Cascade on test")
    ax[1].legend(markerscale=3)
    fig.tight_layout()
    fig.savefig(out / "cascade_test.png", dpi=90)

    fig2, ax2 = plt.subplots(figsize=(12, 6))
    piv = cv.pivot_table(index="candidate", columns="name", values="MAPE_%")[[SEGMENTS[s][0] for s in SEGMENTS]]
    rel = piv - piv.loc["общая модель (l2_global)"]
    im = ax2.imshow(rel.values, cmap="RdYlGn_r", vmin=-1, vmax=1, aspect="auto")
    ax2.set_xticks(range(rel.shape[1]), rel.columns)
    ax2.set_yticks(range(rel.shape[0]), rel.index, fontsize=8)
    for i in range(rel.shape[0]):
        for j in range(rel.shape[1]):
            ax2.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax2.set_title("CV MAPE % of expert candidates by segment (color - difference from global model)")
    fig2.colorbar(im, ax=ax2)
    fig2.tight_layout()
    fig2.savefig(out / "cv_candidates.png", dpi=90)

    print(f"\nкаскад сохранён: {(mdir / 'cascade.joblib').resolve()} ({(mdir / 'cascade.joblib').stat().st_size / 1e6:.1f} МБ), "
          f"время {time.time() - t0:.0f} с")
    print("приложение: streamlit run app.py")
    if not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()
