from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from joblib import load

st.set_page_config(layout="wide")
st.title("Предсказание оценки заказа")

file = st.file_uploader("Загрузи CSV", type="csv")
if file is not None:
    try:
        raw = pd.read_csv(file)
        model_path = Path(__file__).resolve().parents[2] / "models/catboost_classifier_review_score.joblib"
        model = load(model_path)

        features = list(model.feature_names_in_)
        missing = [col for col in features if col not in raw.columns]
        if missing:
            st.error("Отсутствуют признаки модели: " + ", ".join(missing))
        elif raw.empty:
            st.info("В загруженном файле нет заказов.")
        else:
            X = raw[features].copy()
            predictions = np.asarray(model.predict(X)).ravel()
            st.dataframe(raw.assign(PredictedReviewScore=predictions), width="stretch", hide_index=True)
    except FileNotFoundError:
        st.error("Сохрани обученный пайплайн в models/catboost_classifier_review_score.joblib.")
    except (ValueError, KeyError) as error:
        st.error(f"Не удалось обработать данные: {error}")
