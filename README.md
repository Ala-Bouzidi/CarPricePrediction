# 🚘 AutoPredict TN V3

## Prédiction intelligente des prix automobiles sur le marché tunisien

**Réalisé par : Ala Bouzidi**

## Présentation du projet

AutoPredict TN est une solution de Machine Learning permettant d'estimer les prix affichés des véhicules automobiles en Tunisie à partir de leurs caractéristiques techniques et commerciales.

Le projet suit la méthodologie CRISP-DM et intègre le Web Scraping, l'analyse exploratoire, la préparation des données, la modélisation prédictive, l'intelligence artificielle explicable et le déploiement avec Streamlit.

## Dataset

- Source : Tayara.tn.
- Nombre d'annonces après enrichissement : 1 292.
- Nombre d'observations finales : 634.
- Variables explicatives : 13.
- Variable cible : prix automobile en dinars tunisiens.
- Catégories de marques : 39.
- Ensemble d'entraînement : 507 observations.
- Ensemble de test : 127 observations.

## Méthodologie

1. Business Understanding.
2. Data Understanding.
3. Data Preparation.
4. Modeling.
5. Evaluation et Explainable AI.
6. Deployment.

## Modèles étudiés

- Dummy Regressor.
- Linear Regression.
- Ridge Regression.
- Random Forest.
- XGBoost.
- Variantes logarithmiques.
- Modèles optimisés avec GridSearchCV.
- XGBoost avec et sans localisation.

Le modèle final retenu est XGBoost V3 optimisé avec localisation corrigée.

## Performances

| Métrique | Baseline | XGBoost V2 | V3 corrigé | V3 optimisé |
|---|---:|---:|---:|---:|
| MAE (DT) | 31 737,34 | 15 367,89 | 16 765,03 | 15 926,56 |
| RMSE (DT) | 52 618,27 | 24 777,77 | 28 502,54 | 27 888,42 |
| R² | −0,118 | 0,752 | 0,672 | 0,686 |
| MAPE (%) | 65,65 | 39,78 | 41,57 | 38,34 |

Le modèle final réduit la MAE d'environ 49,82 % par rapport à la Baseline.

## Explainable AI et audit scientifique

Les méthodes Permutation Importance et SHAP ont été utilisées pour interpréter les prédictions du modèle.

L'analyse SHAP a révélé une anomalie d'extraction de la localisation concernant 70 annonces. Les localisations ont été corrigées à partir des URLs originales.

Après correction et optimisation, l'âge du véhicule, la puissance fiscale et la marque constituent les principales variables prédictives selon Permutation Importance.

## Fonctionnalités de l'application

- Tableau de bord interactif.
- Estimation personnalisée du prix automobile.
- Sélection dynamique du modèle selon la marque.
- Calcul automatique de l'âge et du kilométrage annuel.
- Explication individuelle avec SHAP.
- Analyse du marché par marque, gamme et localisation.
- Comparaison des performances.
- Exportation des estimations en PDF.
- Exportation des données filtrées en CSV.
- Audit scientifique de la qualité du modèle.

## Technologies utilisées

Python, Pandas, NumPy, BeautifulSoup, Requests, Scikit-learn, XGBoost, SHAP, Matplotlib, Seaborn, Plotly, Streamlit, Joblib, ReportLab, Git et GitHub.

## Installation

Installer les dépendances :

```bash
pip install -r requirements.txt
```

Lancer l'application :

```bash
python -m streamlit run app_v3.py
```

Adresse locale :

http://localhost:8501

Les fichiers du dataset corrigé et du modèle sauvegardé doivent être disponibles dans les dossiers data et models.

## Organisation du projet

```text
projet_voitures/
├── data/
├── models/
├── figures/
├── 01_web_scraping.ipynb
├── 02_data_understanding.ipynb
├── 03_data_preparation_v3.ipynb
├── 04_modeling_v2.ipynb
├── 04_modeling_v3.ipynb
├── app.py
├── app_v3.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Limites et perspectives

- Taille et représentativité limitées du dataset.
- Faible effectif des véhicules de luxe.
- Différence entre prix affichés et prix de transaction.
- Erreurs prédictives encore importantes pour certaines observations.
- Nécessité d'une validation indépendante sur de nouvelles annonces.
- Enrichissement et actualisation périodique des données.

## Conclusion

AutoPredict TN constitue un prototype d'aide à la décision associant Machine Learning, analyse de données et intelligence artificielle explicable pour le marché automobile tunisien.