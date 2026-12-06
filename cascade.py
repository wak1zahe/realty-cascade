"""Общая логика каскада: признаки, сегментатор и предсказание.

Используется и в обучении (Cascade_KingCountyHouses.py), и в приложении (app.py),
поэтому признаки в обоих местах считаются одинаково.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REF_YEAR = 2015   # продажи в данных - май 2014 .. май 2015, возраст дома считаем на 2015 год

# что вводит пользователь
INPUTS = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "waterfront", "view",
          "condition", "grade", "yr_built", "yr_renovated", "zipcode"]
# на чём учатся модели
FEATURES = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "waterfront", "view", "condition",
            "grade", "age", "renovated", "zip_lat", "zip_long", "zip_ppsf", "log_living", "log_lot"]

SEGMENTS = {
    0: ("economy", "Эконом: класс постройки (grade) 6 и ниже"),
    1: ("standard", "Стандарт: grade 7-8"),
    2: ("upper", "Выше среднего: grade 9"),
    3: ("premium", "Премиум: grade 10+ или берег воды или вид 3-4"),
}


def segment(df: pd.DataFrame) -> np.ndarray:
    """Ступень 1 каскада - сегментатор: по характеристикам дома определяет, какая модель его оценивает."""
    s = np.full(len(df), 1)
    s[(df["grade"] <= 6).values] = 0
    s[(df["grade"] == 9).values] = 2
    s[((df["grade"] >= 10) | (df["waterfront"] == 1) | (df["view"] >= 3)).values] = 3
    return s


def zip_table(train: pd.DataFrame) -> pd.DataFrame:
    """Справочник по почтовым индексам (только по обучающей выборке): центр района и медиана цены за кв. фут."""
    z = train.groupby("zipcode").agg(zip_lat=("lat", "mean"), zip_long=("long", "mean"))
    z["zip_ppsf"] = (train["price"] / train["sqft_living"]).groupby(train["zipcode"]).median()
    return z


def features(df: pd.DataFrame, zips: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["zipcode"] = x["zipcode"].astype(int)
    x = x.join(zips, on="zipcode")
    if x[["zip_lat", "zip_long", "zip_ppsf"]].isna().any().any():   # неизвестный индекс - средние по округу
        x[["zip_lat", "zip_long", "zip_ppsf"]] = x[["zip_lat", "zip_long", "zip_ppsf"]].fillna(zips.median())
    x["age"] = REF_YEAR - x["yr_built"]
    x["renovated"] = (x["yr_renovated"] > 0).astype(int)
    x["log_living"] = np.log(x["sqft_living"])
    x["log_lot"] = np.log(x["sqft_lot"])
    return x[FEATURES].astype(float)


def base_predict(name: str, model, X: pd.DataFrame) -> np.ndarray:
    """Цена в $ из базовой модели. Модели 'ppsf' предсказывают log(цена за кв. фут), остальные - log(цена)."""
    p = model.predict(X)
    if "ppsf" in name:
        return np.exp(p) * X["sqft_living"].values
    return np.exp(p)


def predict(cascade: dict, df: pd.DataFrame, details: bool = False):
    """Ступень 2 каскада: каждый дом оценивает модель (или ансамбль) своего сегмента."""
    X = features(df, cascade["zips"])
    seg = segment(df)
    out = np.zeros(len(df))
    parts = []
    for s in np.unique(seg):
        m = seg == s
        expert = cascade["experts"][int(s)]
        preds = {n: base_predict(n, cascade["models"][n], X[m]) for n in expert["members"]}
        out[m] = np.mean(list(preds.values()), axis=0)
        if details:
            parts.append((m, preds))
    if not details:
        return out
    glob = base_predict("l2_global", cascade["models"]["l2_global"], X)
    return out, seg, parts, glob
