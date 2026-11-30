import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
st.set_page_config(page_title="AutoPredict TN", page_icon="🚘", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model_v2.joblib"
DATA_PATH = BASE_DIR / "data" / "cars_clean_v2.csv"
META_PATH = BASE_DIR / "models" / "metadata_v2.json"


# ----------------------------------------------------------------------
# Chargement des ressources (avec gestion d'erreurs)
# ----------------------------------------------------------------------
@st.cache_resource
def charger_modele():
    return joblib.load(MODEL_PATH)


@st.cache_data
def charger_donnees() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data
def charger_metadata() -> dict:
    with open(META_PATH, encoding="utf-8") as f:
        return json.load(f)


try:
    model = charger_modele()
    df = charger_donnees()
    metadata = charger_metadata()
except FileNotFoundError as e:
    st.error(f"Fichier introuvable : {e.filename}")
    st.stop()
except Exception as e:
    st.error(f"Erreur lors du chargement des ressources : {e}")
    st.stop()

# Variables d'entrée du modèle : à adapter selon ton metadata
FEATURES = metadata.get("features") or [c for c in df.columns if c != "prix"]


# ----------------------------------------------------------------------
# Utilitaires
# ----------------------------------------------------------------------
def fmt_dt(valeur: float) -> str:
    """Formate un montant : 45 000 DT."""
    return f"{valeur:,.0f} DT".replace(",", " ")


def predire(entree: dict) -> float:
    X = pd.DataFrame([entree])[FEATURES]
    y = float(model.predict(X)[0])
    # Si le modèle a été entraîné sur log(prix)
    return float(np.expm1(y)) if metadata.get("log_target") else y


def importances_variables():
    """Retourne un DataFrame d'importances, ou None si indisponible."""
    try:
        est = model.steps[-1][1] if hasattr(model, "steps") else model
        valeurs = est.feature_importances_
        if hasattr(model, "steps") and hasattr(model[:-1], "get_feature_names_out"):
            noms = model[:-1].get_feature_names_out()
        else:
            noms = FEATURES
        return (
            pd.DataFrame({"variable": noms, "importance": valeurs})
            .sort_values("importance", ascending=False)
            .head(15)
        )
    except Exception:
        return None


# ----------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------
def page_accueil():
    st.title("🚘 AutoPredict TN")
    st.subheader("Estimation intelligente des prix automobiles")
    st.write(
        "AutoPredict TN est une application basée sur le Machine Learning "
        "permettant d'estimer le prix affiché des voitures sur le marché "
        "automobile tunisien."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Véhicules", f"{len(df):,}".replace(",", " "))
    c2.metric("Marques", df["marque"].nunique())
    c3.metric("Coefficient R²", f"{metadata.get('r2', float('nan')):.3f}")
    c4.metric("Modèle", metadata.get("modele", "N/A"))

    st.divider()
    st.subheader("Distribution des prix")
    fig = px.histogram(
        df, x="prix", nbins=40,
        labels={"prix": "Prix (DT)", "count": "Nombre de véhicules"},
        template="plotly_white",
    )
    fig.add_vline(
        x=df["prix"].median(), line_dash="dash",
        annotation_text=f"Médiane : {fmt_dt(df['prix'].median())}",
    )
    st.plotly_chart(fig, width="stretch")

    st.info(
        "Les estimations constituent une aide à la décision "
        "et non une expertise automobile."
    )


def page_prediction():
    st.title("Estimation du prix automobile")
    st.caption("Renseigne les caractéristiques du véhicule.")

    entree = {}
    colonnes = st.columns(3)

    for i, feat in enumerate(FEATURES):
        with colonnes[i % 3]:
            serie = df[feat]
            if pd.api.types.is_numeric_dtype(serie):
                entree[feat] = st.number_input(
                    feat.replace("_", " ").capitalize(),
                    min_value=float(serie.min()),
                    max_value=float(serie.max()),
                    value=float(serie.median()),
                )
            else:
                entree[feat] = st.selectbox(
                    feat.replace("_", " ").capitalize(),
                    sorted(serie.dropna().unique()),
                )

    if st.button("Estimer le prix", type="primary"):
        try:
            prix = predire(entree)
        except Exception as e:
            st.error(f"Impossible de calculer la prédiction : {e}")
            return

        st.metric("Prix estimé", fmt_dt(prix))

        mae = metadata.get("mae")
        if mae:
            st.caption(
                f"Fourchette indicative : {fmt_dt(max(prix - mae, 0))} "
                f"à {fmt_dt(prix + mae)} (± erreur moyenne du modèle)."
            )

        # Comparaison avec le marché
        similaires = df[df["marque"] == entree.get("marque")] if "marque" in entree else df
        if len(similaires):
            st.write(
                f"Prix médian observé pour ce segment : "
                f"**{fmt_dt(similaires['prix'].median())}**"
            )


def page_analyse():
    st.title("Analyse du marché automobile")

    marques = sorted(df["marque"].dropna().unique())
    choix = st.multiselect("Filtrer par marque", marques, default=marques[:5])
    data = df[df["marque"].isin(choix)] if choix else df

    onglet1, onglet2, onglet3 = st.tabs(["Prix par marque", "Corrélations", "Données"])

    with onglet1:
        fig = px.box(
            data, x="marque", y="prix", template="plotly_white",
            labels={"marque": "Marque", "prix": "Prix (DT)"},
        )
        st.plotly_chart(fig, width="stretch")

        mediane = (
            data.groupby("marque")["prix"].median().sort_values(ascending=False)
            .reset_index()
        )
        st.plotly_chart(
            px.bar(mediane, x="marque", y="prix", template="plotly_white",
                   labels={"prix": "Prix médian (DT)", "marque": "Marque"}),
            width="stretch",
        )

    with onglet2:
        num = data.select_dtypes("number")
        if num.shape[1] > 1:
            fig = px.imshow(
                num.corr(), text_auto=".2f", aspect="auto",
                color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            )
            st.plotly_chart(fig, width="stretch")

    with onglet3:
        st.dataframe(data, width="stretch")
        st.download_button(
            "Télécharger (CSV)",
            data.to_csv(index=False).encode("utf-8"),
            "donnees_filtrees.csv",
            "text/csv",
        )


def page_performances():
    st.title(f"Performances du modèle {metadata.get('modele', '')}")

    c1, c2, c3 = st.columns(3)
    c1.metric("R²", f"{metadata.get('r2', float('nan')):.3f}")
    if "mae" in metadata:
        c2.metric("MAE", fmt_dt(metadata["mae"]))
    if "rmse" in metadata:
        c3.metric("RMSE", fmt_dt(metadata["rmse"]))

    st.divider()
    st.subheader("Variables les plus influentes")
    imp = importances_variables()
    if imp is not None:
        fig = px.bar(
            imp.sort_values("importance"), x="importance", y="variable",
            orientation="h", template="plotly_white",
        )
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Importance des variables indisponible pour ce modèle.")


# ----------------------------------------------------------------------
# Navigation
# ----------------------------------------------------------------------
PAGES = {
    "Accueil": page_accueil,
    "Prédiction du prix": page_prediction,
    "Analyse du marché": page_analyse,
    "Performances et IA": page_performances,
}

st.sidebar.title("🚘 AutoPredict TN")
choix_page = st.sidebar.radio("Navigation", list(PAGES))
st.sidebar.divider()
st.sidebar.caption("Machine Learning | Marché automobile tunisien")

PAGES[choix_page]()