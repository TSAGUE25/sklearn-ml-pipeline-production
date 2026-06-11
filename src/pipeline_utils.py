# -*- coding: utf-8 -*-
"""Construction, optimisation, évaluation et sérialisation du Pipeline sklearn."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, roc_auc_score,
                              confusion_matrix)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate)
from sklearn.pipeline import Pipeline

from .preprocessing import build_preprocessor


def build_pipeline(model=None) -> Pipeline:
    """Construit le Pipeline complet preprocessing + modèle."""
    if model is None:
        model = RandomForestClassifier(
            n_estimators=200, max_depth=8,
            class_weight="balanced", random_state=42, n_jobs=-1
        )
    return Pipeline([("preprocessing", build_preprocessor()), ("model", model)])


def grid_search_pipeline(pipeline: Pipeline, X_train, y_train,
                          param_grid: dict | None = None,
                          cv_splits: int = 5) -> GridSearchCV:
    """Lance GridSearchCV sur le pipeline. Retourne l'objet GridSearchCV fité."""
    if param_grid is None:
        param_grid = {
            "model__n_estimators": [100, 200],
            "model__max_depth":    [5, 8, None],
        }
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    gs = GridSearchCV(pipeline, param_grid, cv=cv, scoring="roc_auc",
                      n_jobs=-1, refit=True, verbose=0)
    gs.fit(X_train, y_train)
    return gs


def compare_models(X_train, y_train, cv_splits: int = 5) -> pd.DataFrame:
    """Compare Logistic Regression vs Random Forest en cross-validation."""
    preprocessor = build_preprocessor()
    candidates = {
        "Logistic Regression": Pipeline([
            ("preprocessing", preprocessor),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]),
        "Random Forest": build_pipeline(),
    }
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    rows = []
    for name, pipe in candidates.items():
        scores = cross_validate(pipe, X_train, y_train, cv=cv,
                                scoring={"auc": "roc_auc", "f1": "f1",
                                         "recall": "recall"},
                                return_train_score=True, n_jobs=-1)
        rows.append({
            "Modèle":    name,
            "AUC CV":    round(scores["test_auc"].mean(), 4),
            "AUC Train": round(scores["train_auc"].mean(), 4),
            "F1 CV":     round(scores["test_f1"].mean(), 4),
            "Recall CV": round(scores["test_recall"].mean(), 4),
            "Overfit":   round(scores["train_auc"].mean() - scores["test_auc"].mean(), 4),
        })
    return pd.DataFrame(rows)


def evaluate_pipeline(pipeline, X_test, y_test) -> dict:
    """Calcule les métriques sur le jeu de test."""
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    auc     = roc_auc_score(y_test, y_proba)
    report  = classification_report(y_test, y_pred,
                                     target_names=["Non-souscrit", "Souscrit"],
                                     output_dict=True)
    print(f"ROC-AUC  : {auc:.4f}")
    print(classification_report(y_test, y_pred,
                                 target_names=["Non-souscrit", "Souscrit"]))
    return {"roc_auc": auc, "report": report,
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()}


def save_pipeline(pipeline, metrics: dict, output_dir: str | Path = "models",
                  version: str = "v1") -> Path:
    """Sérialise le pipeline + métadonnées dans output_dir."""
    out = Path(output_dir)
    out.mkdir(exist_ok=True)
    pkl_path  = out / f"pipeline_souscription_{version}.pkl"
    meta_path = out / f"pipeline_metadata_{version}.json"

    joblib.dump(pipeline, pkl_path)
    meta = {
        "version": version,
        "roc_auc": metrics.get("roc_auc"),
        "note":    "Données simulées — portfolio Emmanuel TSAGUE",
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Pipeline sauvegardé : {pkl_path}")
    return pkl_path


def predict_single(pkl_path: str | Path, client: dict) -> dict:
    """Charge le pipeline et prédit pour un client unique."""
    pipe  = joblib.load(pkl_path)
    X_new = pd.DataFrame([client])
    pred  = pipe.predict(X_new)[0]
    proba = pipe.predict_proba(X_new)[0, 1]
    return {"souscription": bool(pred), "probabilite": round(float(proba), 4)}
