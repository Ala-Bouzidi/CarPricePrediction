
# 🚘 AutoPredict TN

### Intelligent Car Price Prediction — Tunisian Market

## 1. Présentation du projet

AutoPredict TN est une application intelligente
d'estimation des prix automobiles sur le marché
tunisien, basée sur le Machine Learning et
l'intelligence artificielle explicable (XAI).

## 2. Objectifs

- Collecter des annonces automobiles réelles.
- Détecter et corriger les anomalies.
- Identifier les facteurs influençant les prix.
- Comparer plusieurs modèles de régression.
- Prédire les prix des véhicules.
- Expliquer les prédictions avec SHAP.
- Déployer une application interactive.

## 3. Source des données

Source : Tayara.tn

Méthode : Web Scraping avec Requests et BeautifulSoup.

### Évolution du dataset

| Phase | Nombre d'annonces |
|---|---:|
| Collecte initiale | 600 |
| Collecte complémentaire | 1134 |
| Enrichissement haut de gamme | 1292 |
| Dataset validé et nettoyé | 634 |

Le dataset final contient 13 variables explicatives
et une variable cible : le prix en dinars tunisiens.

## 4. Méthodologie CRISP-DM

1. Business Understanding
2. Data Understanding
3. Data Preparation
4. Modeling
5. Evaluation
6. Deployment

## 5. Modèles étudiés

- Dummy Regressor (Baseline)
- Linear Regression
- Ridge Regression
- Random Forest
- XGBoost
- Modèles avec transformation logarithmique

Le modèle final retenu est XGBoost.

## 6. Résultats

| Indicateur | Baseline | XGBoost |
|---|---:|---:|
| MAE (DT) | 31737.34 | 15367.89 |
| RMSE (DT) | 52618.27 | 24777.78 |
| R² | -0.118 | 0.752 |
| MAPE | - | 39.78 % |

## 7. Organisation du projet

- 01_web_scraping.ipynb : collecte des données
- 02_data_understanding.ipynb : analyse exploratoire
- 03_data_preparation_v3.ipynb : préparation finale
- 04_modeling_v2.ipynb : entraînement et évaluation
- data/ : datasets et fichiers de collecte
- models/ : modèle entraîné et performances
- archives/ : anciennes versions du projet
- app.py : application Streamlit
- requirements.txt : dépendances Python
- README.md : documentation du projet

## 8. Fonctionnalités

- Estimation personnalisée du prix automobile
- Sélection dynamique de la marque et du modèle
- Identification de la gamme automobile
- Comparaison avec des annonces similaires
- Explicabilité individuelle avec SHAP
- Dashboard interactif
- Analyse des performances
- Exportation des estimations en PDF

## 9. Installation

Depuis la racine du projet :

```bash
python -m pip install -r requirements.txt
```

## 10. Exécution de l'application

```bash
python -m streamlit run app.py
```

Adresse locale : http://localhost:8501

Le dataset nettoyé et le modèle entraîné doivent
être disponibles dans leurs dossiers respectifs.

## 11. Limites

- Les prix correspondent aux annonces affichées
  et non aux transactions réellement effectuées.
- Certaines caractéristiques sont manquantes.
- Les véhicules de luxe sont peu représentés.
- Le MAPE global reste relativement élevé.
- Le dataset ne représente pas nécessairement
  l'ensemble du marché automobile tunisien.
- Une validation indépendante est recommandée.

## 12. Perspectives

- Automatisation de la collecte des annonces
- Enrichissement régulier du dataset
- Amélioration de la précision prédictive
- Quantification de l'incertitude
- Déploiement en ligne

---
Projet académique — Machine Learning 2026/2027
