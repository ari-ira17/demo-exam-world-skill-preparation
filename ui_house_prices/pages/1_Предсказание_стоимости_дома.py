import pandas as pd
import streamlit as st
st.set_page_config(layout="wide")
from joblib import load

st.title("Предсказание стоимости дома")

file = st.file_uploader("Загрузи CSV", type="csv")
if file is not None:
    raw = pd.read_csv(file)
    raw = raw.drop(columns=["Id"], errors="ignore")
    y_actual = raw.pop("SalePrice") if "SalePrice" in raw.columns else None
    model = load("../models/catboost_regressor_saleprice.joblib")
    mappings = load("../models/saleprices_category_mappings.joblib")

    features = list(model.feature_names_in_)
    missing = [col for col in features if col not in raw.columns]

    X = raw[features].copy()
    for col in X.columns.intersection(mappings):
        X[col] = X[col].map(mappings[col])

    st.dataframe(raw.assign(PredictedSalePrice=model.predict(X)), width="stretch", hide_index=True)
