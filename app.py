"""Приложение: прогноз стоимости дома в King County (Сиэтл и окрестности) по каскаду моделей.

Запуск:  streamlit run app.py     (или в Docker, см. README)
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from cascade import SEGMENTS, base_predict, features, predict

MODEL_PATH = Path(__file__).parent / "models" / "cascade.joblib"
GRADES = {1: "1-3 - времянка", 4: "4 - очень низкий", 5: "5 - низкий", 6: "6 - ниже среднего", 7: "7 - средний",
          8: "8 - хороший", 9: "9 - выше среднего", 10: "10 - высокий", 11: "11 - очень высокий",
          12: "12 - люкс", 13: "13 - особняк"}
SQFT_IN_M2 = 10.7639


@st.cache_resource
def load():
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Каскад моделей: цена дома", page_icon="🏠", layout="centered")
casc = load()

st.title("Прогноз стоимости дома")
st.caption("King County, штат Вашингтон (Сиэтл и окрестности). Цены продаж мая 2014 - мая 2015 года, в долларах США. "
           "Прогноз строит каскад: сегментатор выбирает модель, обученную быть точной именно для такого жилья.")

with st.form("house"):
    c1, c2 = st.columns(2)
    zips = casc["zip_list"]
    zipcode = c1.selectbox("Почтовый индекс (район)", zips, index=zips.index(98103) if 98103 in zips else 0)
    grade = c2.selectbox("Класс постройки (grade)", list(range(1, 14)), index=6,
                         format_func=lambda g: GRADES.get(g, GRADES[1] if g < 4 else str(g)))
    sqft_living = c1.number_input("Жилая площадь, кв. футы", 290, 13540, 1910, step=10)
    sqft_lot = c2.number_input("Участок, кв. футы", 520, 1651359, 7618, step=100)
    c1.caption(f"≈ {sqft_living / SQFT_IN_M2:.0f} м² жилья")
    c2.caption(f"≈ {sqft_lot / SQFT_IN_M2 / 100:.1f} соток")
    bedrooms = c1.number_input("Спален", 0, 15, 3)
    bathrooms = c2.number_input("Ванных (0,25 - туалет, 0,5 - без ванны)", 0.0, 8.0, 2.25, step=0.25)
    floors = c1.selectbox("Этажей", [1.0, 1.5, 2.0, 2.5, 3.0, 3.5], index=0)
    condition = c2.selectbox("Состояние", [1, 2, 3, 4, 5], index=2,
                             format_func=lambda v: {1: "1 - плохое", 2: "2 - ниже среднего", 3: "3 - среднее",
                                                    4: "4 - хорошее", 5: "5 - отличное"}[v])
    yr_built = c1.number_input("Год постройки", 1900, 2015, 1975)
    yr_renovated = c2.number_input("Год капремонта (0 - не было)", 0, 2015, 0)
    view = c1.selectbox("Вид из окон", [0, 1, 2, 3, 4], index=0,
                        format_func=lambda v: {0: "0 - обычный", 1: "1", 2: "2", 3: "3 - хороший", 4: "4 - отличный"}[v])
    waterfront = c2.checkbox("Участок на берегу воды")
    go = st.form_submit_button("Рассчитать стоимость", type="primary")

if go:
    house = pd.DataFrame([{"bedrooms": bedrooms, "bathrooms": bathrooms, "sqft_living": sqft_living,
                           "sqft_lot": sqft_lot, "floors": floors, "waterfront": int(waterfront), "view": view,
                           "condition": condition, "grade": grade, "yr_built": yr_built,
                           "yr_renovated": yr_renovated, "zipcode": zipcode}])
    price, seg, parts, glob = predict(casc, house, details=True)
    s = int(seg[0])
    e = casc["experts"][s]
    err = e["cv_mape"] / 100

    st.metric("Прогнозная стоимость", f"${price[0]:,.0f}")
    st.write(f"Типичная ошибка для такого жилья ±{e['cv_mape']:.0f} %: примерно "
             f"**${price[0] * (1 - err):,.0f} - ${price[0] * (1 + err):,.0f}**.")

    st.subheader("Как считал каскад")
    st.markdown(f"**Ступень 1 - сегментатор:** дом отнесён к сегменту **{SEGMENTS[s][1]}**.")
    st.markdown(f"**Ступень 2 - эксперт сегмента:** {e['candidate']} "
                f"(ошибка на кросс-валидации {e['cv_mape']:.2f} %, у одной общей модели {e['cv_mape_global']:.2f} %).")
    comp = parts[0][1]
    st.dataframe(pd.DataFrame({"модель эксперта": list(comp), "прогноз, $": [f"{v[0]:,.0f}" for v in comp.values()]}),
                 hide_index=True, width="stretch")
    st.caption(f"Итог - среднее моделей эксперта. Для сравнения, одна общая модель дала бы ${glob[0]:,.0f}.")
    X = features(house, casc["zips"])
    st.caption(f"Район {zipcode}: медианная цена ${X['zip_ppsf'].iloc[0]:,.0f} за кв. фут "
               f"(≈ ${X['zip_ppsf'].iloc[0] * SQFT_IN_M2:,.0f} за м²).")

with st.expander("Модели каскада"):
    st.dataframe(pd.DataFrame([{"сегмент": SEGMENTS[k][1], "эксперт": v["candidate"], "модели": " + ".join(v["members"]),
                                "MAPE CV, %": v["cv_mape"], "MAPE общей модели, %": v["cv_mape_global"]}
                               for k, v in casc["experts"].items()]), hide_index=True, width="stretch")
    t = pd.DataFrame(casc["test"])
    t = t[t.segment == "все"][["model", "MAPE_%", "within_10%", "MAE_$", "R2"]]
    st.write("Качество на отложенном тесте (4323 продажи):")
    st.dataframe(t.round(3), hide_index=True, width="stretch")
