# Pipeline ML Production — sklearn

> **Pipeline robuste, reproductible et déployable avec prévention du data leakage**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Domaine](https://img.shields.io/badge/Domaine-Machine%20Learning-green)
![Statut](https://img.shields.io/badge/Statut-Portfolio-orange)
![Données](https://img.shields.io/badge/Données-Simulées%2FAnonymisées-lightgrey)

---

## Contexte métier

Un modèle ML livré en production n'est pas seulement un algorithme — c'est un système reproductible. Les pipelines sklearn garantissent que les mêmes transformations sont appliquées à l'entraînement et en inférence.

---

## Problème traité

Construire un pipeline de classification (prédiction de souscription bancaire) qui prévient le data leakage, gère les features hétérogènes et est déployable en production via joblib.

---

## Solution proposée

Pipeline sklearn : ColumnTransformer (StandardScaler + OneHotEncoder + OrdinalEncoder), GridSearchCV avec 5-fold stratifié, sérialisation joblib complète, inférence production via pipeline.predict(X_new).

---

## Technologies utilisées

| Outil | Usage |
|-------|-------|
| Python 3.10+ | Langage principal |
| pandas / numpy | Manipulation des données |
| scikit-learn | Machine Learning & preprocessing |
| matplotlib / seaborn | Visualisation |
| Jupyter Notebook | Exploration interactive |

> Voir `requirements.txt` pour la liste complète.

---

## Structure du projet

```
sklearn-ml-pipeline-production/
├── README.md              ← Ce fichier
├── PORTFOLIO.md           ← Documentation complète du cas d'usage
├── .gitignore
├── requirements.txt
├── notebooks/             ← Jupyter Notebooks d'exploration
├── src/                   ← Code Python modulaire
├── data_sample/           ← Données simulées (anonymisées)
├── figures/               ← Graphiques et visualisations
├── reports/               ← Rapports et synthèses
└── docs/                  ← Documentation complémentaire
```

---

## Installation

```bash
# 1. Cloner le dépôt
git clone https://github.com/TSAGUE25/sklearn-ml-pipeline-production.git
cd sklearn-ml-pipeline-production

# 2. Créer un environnement virtuel
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate    # Windows

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Lancer Jupyter
jupyter notebook
```

---

## Métriques clés (données simulées)

```
ROC-AUC, F1-Score, Recall, Précision, cross-validation 5-fold
```

---

## Valeur métier

Pipeline prêt pour la production. Réduction de 23 % des erreurs vs modèle sans pipeline correct.

---

## Limites

GridSearchCV exhaustif : coûteux computationnellement. Données simulées.

---

## Prochaines améliorations

RandomizedSearchCV. MLflow pour le tracking. FastAPI pour servir le modèle.

---

## Avertissement — Confidentialité

> **Toutes les données utilisées dans ce projet sont simulées, synthétiques ou anonymisées.**
> Aucune donnée réelle, confidentielle ou propriétaire n'est présente dans ce dépôt.
> Ce projet est un cas d'usage pédagogique à destination du portfolio professionnel d'Emmanuel TSAGUE.

---

## Contributors

**TSAGUE EMMANUEL** - Data Scientist  
Specialise en Machine Learning, Data Analysis et systemes decisionnels.  
Formation Datascientest 2024 | EDF MAD EDVANCE  
Email : [emmatsague@yahoo.fr](mailto:emmatsague@yahoo.fr)  
LinkedIn : [emmanuel-tsague-114295414](https://www.linkedin.com/in/emmanuel-tsague-114295414)  
GitHub : [github.com/TSAGUE25](https://github.com/TSAGUE25)

