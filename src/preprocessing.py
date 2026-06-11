# -*- coding: utf-8 -*-
"""ColumnTransformer : preprocessing hétérogène sans data leakage."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler

COLS_NUM     = ["age", "solde_eur", "nb_appels", "jours_depuis_contact"]
COLS_OHE     = ["emploi", "contact", "defaut"]
COLS_ORDINAL = ["education"]
EDUCATION_ORDER = [["primaire", "secondaire", "superieure"]]


def build_preprocessor() -> ColumnTransformer:
    """Retourne un ColumnTransformer prêt à être intégré dans un Pipeline."""
    num = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    ohe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    ordinal = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=EDUCATION_ORDER,
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])
    return ColumnTransformer(
        transformers=[
            ("num",     num,     COLS_NUM),
            ("ohe",     ohe,     COLS_OHE),
            ("ordinal", ordinal, COLS_ORDINAL),
        ],
        remainder="drop",
    )
