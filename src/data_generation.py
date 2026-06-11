# -*- coding: utf-8 -*-
"""Génération des données simulées (Bank Marketing — domaine public, adapté)."""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_bank_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Génère un dataset simulé de souscription bancaire."""
    np.random.seed(seed)
    df = pd.DataFrame({
        "age":         np.random.randint(18, 75, n),
        "emploi":      np.random.choice(
            ["cadre", "ouvrier", "etudiant", "retraite", "independant", "chomeur"],
            n, p=[0.25, 0.30, 0.10, 0.15, 0.15, 0.05]),
        "education":   np.random.choice(
            ["primaire", "secondaire", "superieure"], n, p=[0.20, 0.50, 0.30]),
        "defaut":      np.random.choice(["oui", "non"], n, p=[0.02, 0.98]),
        "solde_eur":   np.random.normal(1500, 3000, n).astype(int),
        "contact":     np.random.choice(
            ["telephone", "mobile", "inconnu"], n, p=[0.30, 0.50, 0.20]),
        "nb_appels":   np.random.randint(1, 15, n),
        "jours_depuis_contact": np.random.choice(list(range(365)) + [-1], n),
    })
    score = (
        df["age"].between(30, 55).astype(int) * 0.15
        + (df["education"] == "superieure").astype(int) * 0.10
        + (df["solde_eur"] > 2000).astype(int) * 0.12
        + (df["nb_appels"] <= 3).astype(int) * 0.08
        + np.random.uniform(-0.05, 0.05, n)
    )
    df["souscription"] = (0.10 + score > 0.20).astype(int)
    return df


def load_or_generate(csv_path: str | Path = None) -> pd.DataFrame:
    """Charge le CSV si présent, sinon génère les données."""
    if csv_path and Path(csv_path).exists():
        return pd.read_csv(csv_path)
    return generate_bank_data()


if __name__ == "__main__":
    out = Path(__file__).parent.parent / "data_sample" / "bank_subscription_simulated.csv"
    df = generate_bank_data()
    df.to_csv(out, index=False)
    print(f"Fichier généré : {out}  ({len(df)} lignes, taux souscription : {df.souscription.mean():.1%})")
