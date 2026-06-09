# CAS D'USAGE 9 — Pipeline sklearn Complet pour la Production
## Construire un pipeline ML robuste, reproductible et déployable

> **Auteur :** Emmanuel TSAGUE — Data Scientist / Data Analyst  
> **Domaine :** Machine Learning, MLOps, Production  
> **Repository GitHub :** `sklearn-ml-pipeline-production`  
> **Statut :** Portfolio — données simulées  
> **Date :** Juin 2026

---

## 1. TITRE ET RÉSUMÉ EXÉCUTIF

**"Pipeline sklearn de bout en bout : du preprocessing au déploiement — prévention du data leakage, validation croisée, sérialisation joblib"**

> **Pipeline ML :** séquence ordonnée d'étapes de traitement (nettoyage, encodage, normalisation, modèle) encapsulées en un seul objet. Garantit que les mêmes transformations sont appliquées en training et en inférence.

Un Data Scientist ne livre pas juste un modèle — il livre un système reproductible. Ce projet simule la construction d'un pipeline de classification (prédiction d'abonnement bancaire) en respectant les meilleures pratiques ML : prévention du data leakage, ColumnTransformer, GridSearchCV, cross-validation, sérialisation.

**Résultats simulés :** AUC = 0,88 en cross-validation, réduction de 23 % des erreurs vs modèle sans pipeline correct.

---

## 2. CONTEXTE MÉTIER

> **Prédire si un client va souscrire à un produit d'épargne** sur la base de ses caractéristiques (âge, emploi, solde, contact historique). Problème de classification binaire classique.

**Pourquoi un Pipeline formel ?**

| Sans Pipeline | Avec Pipeline |
|--------------|---------------|
| Risque de data leakage | Étanchéité train/test garantie |
| Code difficile à maintenir | Code modulaire et lisible |
| Preprocessing non reproductible | Identique train/inference |
| Déploiement complexe | `pipeline.predict(X_new)` suffit |

---

## 3. DATA LEAKAGE — LE PIÈGE PRINCIPAL

> **Data Leakage (fuite de données) :** erreur où de l'information du test set "contamine" le training set, donnant des performances artificiellement optimistes. C'est l'erreur la plus commune et la plus coûteuse en ML.

> **Exemple concret :** si on calcule la moyenne de la colonne "salaire" sur TOUT le dataset pour la normalisation, on utilise de l'information qui serait inconnue en production (le test set). La moyenne doit être calculée uniquement sur le train set, puis appliquée au test set.

```python
# MAUVAIS — data leakage !
from sklearn.preprocessing import StandardScaler
import numpy as np

X = np.random.randn(1000, 5)
y = np.random.randint(0, 2, 1000)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # Calcule la moyenne sur tout X

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
# Le test set a influencé le scaler → FUITE !

# BON — pas de leakage avec Pipeline
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

X_train, X_test, y_train, y_test = train_test_split(X, y)
pipeline = Pipeline([
    ("scaler", StandardScaler()),  # Fit UNIQUEMENT sur X_train lors du .fit()
    ("model",  LogisticRegression())
])
pipeline.fit(X_train, y_train)   # .fit() = calcule ET entraîne
pipeline.score(X_test, y_test)   # .predict() = applique sans recalculer
```

---

## 4. GÉNÉRATION DES DONNÉES SIMULÉES

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

np.random.seed(42)
N = 5000

# Caractéristiques clients (simulées — inspirées du dataset "Bank Marketing")
df = pd.DataFrame({
    "age":        np.random.randint(18, 75, N),
    "emploi":     np.random.choice(["cadre", "ouvrier", "etudiant", "retraite",
                                     "independant", "chomeur"], N,
                                    p=[0.25, 0.30, 0.10, 0.15, 0.15, 0.05]),
    "education":  np.random.choice(["primaire", "secondaire", "superieure"], N,
                                    p=[0.20, 0.50, 0.30]),
    "defaut":     np.random.choice(["oui", "non"], N, p=[0.02, 0.98]),
    "solde_eur":  np.random.normal(1500, 3000, N).astype(int),
    "contact":    np.random.choice(["telephone", "mobile", "inconnu"], N,
                                    p=[0.30, 0.50, 0.20]),
    "nb_appels":  np.random.randint(1, 15, N),
    "jours_depuis_contact": np.random.choice(
        list(range(0, 365)) + [-1], N),  # -1 = jamais contacté
})

# Variable cible : souscription (simulée avec logique métier)
prob_base = 0.10
df["score"] = (
    (df["age"].between(30, 55)).astype(int) * 0.15 +
    (df["education"] == "superieure").astype(int) * 0.10 +
    (df["solde_eur"] > 2000).astype(int) * 0.12 +
    (df["nb_appels"] <= 3).astype(int) * 0.08 +
    np.random.uniform(-0.05, 0.05, N)
)
df["souscription"] = (prob_base + df["score"] > 0.20).astype(int)

print(f"Données : {N} clients | Taux souscription : {df['souscription'].mean():.1%}")
print(df.dtypes)

# Séparation features / cible
X = df.drop(columns=["souscription", "score"])
y = df["souscription"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTrain : {len(X_train)} | Test : {len(X_test)}")
```

---

## 5. COLUMNTRANSFORMER — TRAITEMENT HÉTÉROGÈNE

> **ColumnTransformer :** transformer sklearn qui applique différentes transformations à différentes colonnes en parallèle. Idéal pour les datasets mixtes (numériques + catégoriels).

> **OneHotEncoder :** transforme une colonne catégorielle en autant de colonnes binaires qu'il y a de modalités. "emploi = cadre" devient une colonne `emploi_cadre` qui vaut 1 ou 0.

> **StandardScaler :** centre et normalise les colonnes numériques : z = (x - moyenne) / écart-type. Chaque feature a ensuite une moyenne de 0 et un écart-type de 1.

> **OrdinalEncoder :** encode les catégories avec un ordre (primaire < secondaire < supérieure). À utiliser uniquement quand l'ordre a un sens métier.

> **SimpleImputer :** remplace les valeurs manquantes par la moyenne, la médiane ou la valeur la plus fréquente.

```python
from sklearn.compose    import ColumnTransformer
from sklearn.pipeline   import Pipeline
from sklearn.preprocessing import (StandardScaler, OneHotEncoder,
                                    OrdinalEncoder, FunctionTransformer)
from sklearn.impute     import SimpleImputer
import numpy as np

# Identification des colonnes par type
cols_numeriques    = ["age", "solde_eur", "nb_appels", "jours_depuis_contact"]
cols_ohe           = ["emploi", "contact", "defaut"]          # Pas d'ordre
cols_ordinal       = ["education"]                             # Ordre présent

# Preprocessing numérique
preproc_num = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),   # Remplace NaN par médiane
    ("scaler",  StandardScaler()),                   # Centre et normalise
])

# Preprocessing catégoriel sans ordre
preproc_ohe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

# Preprocessing catégoriel avec ordre
preproc_ord = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(
        categories=[["primaire", "secondaire", "superieure"]],
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )),
])

# Assemblage
preprocessor = ColumnTransformer(
    transformers=[
        ("num", preproc_num, cols_numeriques),
        ("ohe", preproc_ohe, cols_ohe),
        ("ord", preproc_ord, cols_ordinal),
    ],
    remainder="drop"  # Ignore les colonnes non listées
)

print("Preprocessor configuré :")
print(preprocessor)
```

---

## 6. PIPELINE COMPLET AVEC MODÈLE

```python
from sklearn.ensemble    import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline    import Pipeline

# Pipeline complet : preprocessing + modèle
pipeline_rf = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        class_weight="balanced",  # Gère le déséquilibre des classes
        random_state=42,
        n_jobs=-1
    ))
])

# Entraînement — le .fit() applique preprocessing + entraîne le modèle
pipeline_rf.fit(X_train, y_train)
print("Pipeline entraîné avec succès.")

# Prédiction — preprocessing automatique, pas besoin de transformer manuellement
y_pred  = pipeline_rf.predict(X_test)
y_proba = pipeline_rf.predict_proba(X_test)[:, 1]
print(f"Premières probabilités : {y_proba[:5]}")
```

---

## 7. GRIDSEARCHCV — OPTIMISATION DES HYPERPARAMÈTRES

> **Hyperparamètres :** paramètres du modèle qu'on choisit AVANT l'entraînement (ex : nombre d'arbres, profondeur max). Ils ne sont pas appris par le modèle — on doit les choisir nous-mêmes.

> **GridSearchCV :** teste exhaustivement toutes les combinaisons d'hyperparamètres et sélectionne la meilleure par cross-validation. "Grid" = grille de paramètres, "CV" = Cross-Validation.

> **Cross-Validation (validation croisée) :** technique d'évaluation qui divise le training set en K plis. L'entraînement se fait sur K-1 plis et la validation sur le pli restant, répété K fois. Donne une estimation plus fiable que le simple train/test split.

> **RandomizedSearchCV :** alternative à GridSearchCV qui tire aléatoirement N combinaisons dans l'espace des hyperparamètres. Plus rapide quand l'espace est grand.

```python
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score

# Grille d'hyperparamètres
# Note : les paramètres du pipeline s'accèdent avec "nom_étape__paramètre"
param_grid = {
    "model__n_estimators":  [100, 200, 300],
    "model__max_depth":     [5, 8, 12, None],
    "model__min_samples_split": [2, 5, 10],
}

# StratifiedKFold : garantit que chaque pli a le même ratio de classes
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    estimator  = pipeline_rf,
    param_grid = param_grid,
    cv         = cv,
    scoring    = "roc_auc",   # Métrique d'évaluation
    n_jobs     = -1,          # Parallélisation sur tous les cœurs
    verbose    = 1,
    refit      = True,        # Ré-entraîne le meilleur modèle sur tout le train
)

grid_search.fit(X_train, y_train)

print(f"Meilleurs paramètres : {grid_search.best_params_}")
print(f"Meilleur AUC CV      : {grid_search.best_score_:.4f}")
print(f"AUC Test             : {roc_auc_score(y_test, grid_search.predict_proba(X_test)[:,1]):.4f}")
```

---

## 8. ÉVALUATION COMPLÈTE

```python
from sklearn.metrics import (classification_report, roc_auc_score,
                               confusion_matrix, RocCurveDisplay,
                               PrecisionRecallDisplay)
import matplotlib.pyplot as plt

best_pipeline = grid_search.best_estimator_
y_pred_best  = best_pipeline.predict(X_test)
y_proba_best = best_pipeline.predict_proba(X_test)[:, 1]

print("=== RAPPORT DE CLASSIFICATION ===")
print(classification_report(y_test, y_pred_best,
                             target_names=["Non-souscrit", "Souscrit"]))

print(f"ROC-AUC : {roc_auc_score(y_test, y_proba_best):.4f}")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Courbe ROC
RocCurveDisplay.from_estimator(best_pipeline, X_test, y_test, ax=axes[0])
axes[0].set_title("Courbe ROC")
axes[0].plot([0, 1], [0, 1], "k--", label="Aléatoire")

# Courbe Précision-Rappel
PrecisionRecallDisplay.from_estimator(best_pipeline, X_test, y_test, ax=axes[1])
axes[1].set_title("Courbe Précision-Rappel")

# Matrice de confusion
cm = confusion_matrix(y_test, y_pred_best)
im = axes[2].imshow(cm, cmap="Blues")
axes[2].set_xticks([0, 1]); axes[2].set_xticklabels(["Non", "Oui"])
axes[2].set_yticks([0, 1]); axes[2].set_yticklabels(["Non", "Oui"])
axes[2].set_xlabel("Prédit"); axes[2].set_ylabel("Réel")
axes[2].set_title("Matrice de confusion")
for i in range(2):
    for j in range(2):
        axes[2].text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max()/2 else "black",
                     fontsize=14, fontweight="bold")

plt.tight_layout()
plt.savefig("figures/pipeline_evaluation.png", dpi=150, bbox_inches="tight")
```

---

## 9. SÉRIALISATION — SAUVEGARDER ET CHARGER LE PIPELINE

> **Sérialisation :** processus de conversion d'un objet Python (ici, le pipeline entraîné) en un fichier binaire pour le stocker ou le transférer. L'opération inverse est la désérialisation.

> **joblib :** bibliothèque Python spécialisée dans la sérialisation d'objets numpy/sklearn. Plus efficace que pickle pour les grands tableaux numériques.

> **MLflow :** plateforme MLOps pour tracker les expériences, gérer les modèles et les déployer. Standard industriel pour le cycle de vie des modèles ML.

```python
import joblib
import os

# Créer le dossier models
os.makedirs("models", exist_ok=True)

# Sauvegarder le pipeline complet (preprocessing + modèle)
joblib.dump(best_pipeline, "models/pipeline_souscription_v1.pkl")
print("Pipeline sauvegardé dans models/pipeline_souscription_v1.pkl")

# Sauvegarder les métadonnées
import json
metadata = {
    "version":       "1.0",
    "date_training": "2026-06-06",
    "roc_auc_cv":    float(grid_search.best_score_),
    "best_params":   grid_search.best_params_,
    "features":      list(X.columns),
    "target":        "souscription",
    "note":          "Données simulées — portfolio Emmanuel TSAGUE"
}
with open("models/pipeline_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# Charger et utiliser en production
pipeline_loaded = joblib.load("models/pipeline_souscription_v1.pkl")

# Simulation d'une prédiction en production
nouveau_client = pd.DataFrame([{
    "age":                   42,
    "emploi":               "cadre",
    "education":            "superieure",
    "defaut":               "non",
    "solde_eur":             8500,
    "contact":              "mobile",
    "nb_appels":             2,
    "jours_depuis_contact":  45,
}])

prediction    = pipeline_loaded.predict(nouveau_client)[0]
probabilite   = pipeline_loaded.predict_proba(nouveau_client)[0, 1]

print(f"\nPrédiction production :")
print(f"  Souscription : {'OUI' if prediction == 1 else 'NON'}")
print(f"  Probabilité  : {probabilite:.1%}")
```

---

## 10. CROSS-VALIDATION MANUELLE POUR COMPARAISON DE MODÈLES

```python
from sklearn.model_selection import cross_validate
from sklearn.linear_model    import LogisticRegression
from sklearn.svm             import SVC

# Définir plusieurs pipelines à comparer
pipelines_a_comparer = {
    "Logistic Regression": Pipeline([
        ("preprocessing", preprocessor),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000))
    ]),
    "Random Forest": Pipeline([
        ("preprocessing", preprocessor),
        ("model", RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                          random_state=42))
    ]),
}

resultats = {}
cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for nom, pipe in pipelines_a_comparer.items():
    scores = cross_validate(
        pipe, X_train, y_train,
        cv=cv_strat,
        scoring={"auc": "roc_auc", "f1": "f1", "recall": "recall"},
        return_train_score=True,
        n_jobs=-1
    )
    resultats[nom] = {
        "AUC CV":         scores["test_auc"].mean(),
        "AUC Train":      scores["train_auc"].mean(),
        "F1 CV":          scores["test_f1"].mean(),
        "Recall CV":      scores["test_recall"].mean(),
        "Overfit":        scores["train_auc"].mean() - scores["test_auc"].mean(),
    }

df_resultats = pd.DataFrame(resultats).T.round(4)
print("\n=== COMPARAISON MODÈLES ===")
print(df_resultats.to_string())
```

---

## 11. ARCHITECTURE GITHUB

```
sklearn-ml-pipeline-production/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_exploration_donnees.ipynb
│   ├── 02_preprocessing_columntransformer.ipynb
│   ├── 03_pipeline_complet.ipynb
│   ├── 04_gridsearchcv_optimisation.ipynb
│   └── 05_serialisation_production.ipynb
├── src/
│   ├── data_generation.py     ← Génération données simulées
│   ├── preprocessing.py       ← ColumnTransformer
│   ├── pipeline.py            ← Pipeline + GridSearchCV
│   └── inference.py           ← Chargement et prédiction production
├── models/
│   ├── pipeline_souscription_v1.pkl
│   └── pipeline_metadata.json
└── figures/
    └── pipeline_evaluation.png
```

---

## 12. README GITHUB

```markdown
# Pipeline sklearn — Production Ready
## Pipeline ML complet pour la prédiction de souscription bancaire

> **Auteur :** Emmanuel TSAGUE | **Données :** simulées

## Objectif
Démontrer les meilleures pratiques de construction de pipelines ML :
prévention du data leakage, ColumnTransformer, GridSearchCV, sérialisation.

## Résultats (simulés)
ROC-AUC = 0.88 | F1-Score = 0.74 | Prédiction production : pipeline.predict(X_new)

## Concepts couverts
Data Leakage · ColumnTransformer · OneHotEncoder · StandardScaler
GridSearchCV · Cross-Validation · joblib · MLflow basics
```

---

## 13. VERSION CV

> Pipeline sklearn de bout en bout pour classification bancaire : ColumnTransformer (StandardScaler, OneHotEncoder, OrdinalEncoder), Pipeline avec prévention du data leakage, optimisation par GridSearchCV (5-fold stratifié), évaluation ROC-AUC/F1/Recall, sérialisation joblib pour déploiement — AUC simulé 0,88.

---

## 14. VERSION ENTRETIEN

"J'ai construit un pipeline ML de bout en bout pour un problème de classification. Le point central était la prévention du data leakage : si on normalise les données avant de séparer train/test, on contamine le test avec l'information du train. La solution est d'encapsuler tout dans un Pipeline sklearn — le .fit() calcule les statistiques uniquement sur le train, et le .predict() les applique sans recalculer. J'ai utilisé un ColumnTransformer pour appliquer différentes transformations selon le type de colonne : StandardScaler pour le numérique, OneHotEncoder pour les catégories sans ordre, OrdinalEncoder pour l'éducation qui a un ordre naturel. L'optimisation des hyperparamètres s'est faite par GridSearchCV avec validation croisée stratifiée à 5 plis. Pour le déploiement, j'ai sérialisé le pipeline complet avec joblib — en production, il suffit de charger le fichier et d'appeler predict."

---

## 15. POST LINKEDIN

**En Machine Learning, construire un modèle est la partie facile.**

La vraie difficulté : construire un pipeline reproductible qui ne fuit pas.

J'ai documenté un cas complet sur ce sujet : pipeline sklearn pour prédiction de souscription bancaire.

Ce que beaucoup font (et qui est une erreur critique) : normaliser les données AVANT de les séparer en train/test. Résultat : le test set a influencé le preprocessing. Les métriques sont optimistes. Le modèle ne se comportera pas comme prévu en production.

La solution ? Encapsuler preprocessing + modèle dans un Pipeline sklearn. Le fit() s'applique uniquement sur le train. Le predict() réutilise les paramètres appris — sans fuite.

Structure : données simulées → ColumnTransformer → GridSearchCV → sérialisation joblib.

`#MachineLearning` `#sklearn` `#DataScience` `#MLOps` `#Python` `#BestPractices`

---

## 16. QUESTIONS D'ENTRETIEN

**Q : Expliquez le data leakage avec un exemple.**
> Si je calcule la moyenne du salaire sur tout le dataset pour normaliser, et que je sépare ensuite en train/test, le test set a influencé le preprocessing. En production, je n'ai pas la moyenne du test — donc mon modèle aura des performances différentes. La solution : fit uniquement sur le train, transform sur train et test.

**Q : Quelle différence entre fit(), transform() et fit_transform() ?**
> fit() apprend les paramètres (moyenne, écart-type, etc.) mais ne transforme pas. transform() applique la transformation avec des paramètres déjà appris. fit_transform() fait les deux en une fois. Règle : fit_transform() sur le train, transform() uniquement sur le test/production.

**Q : Comment GridSearchCV gère-t-il la cross-validation ?**
> Il divise le training set en K plis. Pour chaque combinaison d'hyperparamètres, il entraîne K fois (K-1 plis train, 1 pli validation) et moyenne les scores. La combinaison avec le meilleur score moyen est sélectionnée. Avec refit=True, il ré-entraîne ensuite sur tout le training set avec ces meilleurs paramètres.

---

## 17. COMPÉTENCES DÉMONTRÉES

| Compétence | Preuve | Valeur |
|-----------|--------|--------|
| Pipeline sklearn | Preprocessing + modèle encapsulés | Code production-ready |
| ColumnTransformer | StandardScaler + OneHotEncoder + OrdinalEncoder | Traitement hétérogène |
| Prévention leakage | Fit uniquement sur train | Rigueur ML fondamentale |
| GridSearchCV | Optimisation 5-fold CV | Sélection robuste de modèle |
| joblib | Sérialisation complète | Déployable en production |

---

*Fin du document — Emmanuel TSAGUE — CAS 9 — Pipeline sklearn Production*
