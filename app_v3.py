
import json
from pathlib import Path
from io import BytesIO
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import shap

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="AutoPredict TN V3",
    page_icon="🚘",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "cars_clean_v3.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model_v3.joblib"
META_PATH = BASE_DIR / "models" / "metadata_v3.json"

MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "figures"

BLEU_MARINE = "#17365D"
BLEU = "#3276B5"
BLEU_CLAIR = "#E3EDF8"
ORANGE = "#F2A541"
VERT = "#269568"

# ==========================================================
# 2. STYLE DE L'APPLICATION
# ==========================================================

st.markdown("""
<style>

.stApp {
    background-color: #F5F8FC;
}

[data-testid="stSidebar"] {
    background-color: #E3EDF8;
}

h1, h2, h3 {
    color: #17365D !important;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #DCE6F1;
    border-left: 5px solid #3276B5;
}

.stButton > button {
    background-color: #17365D;
    color: white;
    border-radius: 8px;
    padding: 10px 25px;
}

.resultat-prix {
    background-color: #17365D;
    color: white;
    padding: 30px;
    border-radius: 14px;
    text-align: center;
    margin: 15px 0;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# 3. CHARGEMENT DES RESSOURCES
# ==========================================================

@st.cache_resource
def charger_modele():
    return joblib.load(MODEL_PATH)


@st.cache_data
def charger_donnees():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def charger_metadata():

    with open(META_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def charger_tableau(nom):

    chemin = MODELS_DIR / nom

    if chemin.exists():
        return pd.read_csv(chemin)

    return pd.DataFrame()


try:

    model = charger_modele()
    df = charger_donnees()
    metadata = charger_metadata()

except Exception as e:

    st.error(f"Erreur de chargement : {e}")
    st.stop()


FEATURES = metadata["variables"]

ANNEE_REFERENCE = metadata.get(
    "annee_reference", 2026
)

NOM_MODELE = metadata.get(
    "modele", "XGBoost V3 optimise"
)

if not set(FEATURES).issubset(df.columns):

    st.error("Les variables du dataset et du modèle ne correspondent pas.")
    st.stop()

if df["localisation"].astype(str).str.strip().str.lower().eq(
    "voitures"
).any():

    st.error("Le dataset contient encore des localisations incorrectes.")
    st.stop()

# ==========================================================
# 4. FONCTIONS UTILITAIRES
# ==========================================================

def fmt_dt(valeur):

    return f"{valeur:,.0f} DT".replace(",", " ")


def identifier_gamme(prix):

    if prix <= 50000:
        return "Économique"

    elif prix <= 100000:
        return "Intermédiaire"

    elif prix <= 200000:
        return "Premium"

    return "Luxe"


def predire(entree):

    X = pd.DataFrame([entree])[FEATURES]

    prediction = float(model.predict(X)[0])

    if not np.isfinite(prediction) or prediction <= 0:
        raise ValueError("Le prix calculé est non valide.")

    return prediction


def options_categorie(colonne):

    options = (
        df[colonne]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    options = sorted(options)

    return [
        v for v in options
        if v.lower().strip() != "voitures"
    ]


df["gamme"] = pd.cut(
    df["prix"],
    bins=[0, 50000, 100000, 200000, np.inf],
    labels=[
        "Économique",
        "Intermédiaire",
        "Premium",
        "Luxe"
    ]
)

# ==========================================================
# 5. EXPLICABILITE SHAP
# ==========================================================

@st.cache_resource
def charger_explainer():

    preprocessing = model.named_steps["preprocessing"]

    estimateur = model.named_steps["model"]

    noms = preprocessing.get_feature_names_out()

    noms_propres = [
        n.replace("num__", "").replace("cat__", "")
        for n in noms
    ]

    explainer = shap.TreeExplainer(
        estimateur,
        feature_names=noms_propres
    )

    return preprocessing, explainer, noms_propres


def expliquer_prediction(entree):

    preprocessing, explainer, noms = charger_explainer()

    X = pd.DataFrame([entree])[FEATURES]

    X_transforme = preprocessing.transform(X)

    if hasattr(X_transforme, "toarray"):
        X_transforme = X_transforme.toarray()

    X_transforme = np.asarray(
        X_transforme,
        dtype=float
    )

    valeurs_shap = explainer(X_transforme)

    return valeurs_shap, noms


# ==========================================================
# 6. GENERATION DU RAPPORT PDF
# ==========================================================

def generer_pdf(entree, prix, contributions=None):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    elements = []

    elements.append(
        Paragraph(
            "AutoPredict TN V3",
            styles["Title"]
        )
    )

    elements.append(
        Paragraph(
            "Rapport d'estimation automobile",
            styles["Heading2"]
        )
    )

    elements.append(
        Paragraph(
            datetime.now().strftime("%d/%m/%Y"),
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            f"Prix estimé : {fmt_dt(prix)}",
            styles["Heading1"]
        )
    )

    elements.append(
        Paragraph(
            f"Gamme estimée : {identifier_gamme(prix)}",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 20))

    lignes = [["Caractéristique", "Valeur"]]

    for cle, valeur in entree.items():

        if isinstance(valeur, (float, np.floating)):
            valeur = round(float(valeur), 2)

        lignes.append([
            cle.replace("_", " ").capitalize(),
            str(valeur)
        ])

    tableau = Table(
        lignes,
        colWidths=[230, 240],
        repeatRows=1
    )

    tableau.setStyle(TableStyle([

        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor(BLEU_MARINE)),

        ("TEXTCOLOR", (0, 0), (-1, 0),
         colors.white),

        ("FONTNAME", (0, 0), (-1, 0),
         "Helvetica-Bold"),

        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor(BLEU_CLAIR)]),

        ("GRID", (0, 0), (-1, -1),
         0.4, colors.lightgrey),

        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),

        ("TOPPADDING", (0, 0), (-1, -1), 8)

    ]))

    elements.append(tableau)

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            "Performances du modèle",
            styles["Heading2"]
        )
    )

    elements.append(
        Paragraph(
            f"Modèle : {NOM_MODELE}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"R2 : {metadata['r2']:.3f}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"MAE : {fmt_dt(metadata['mae'])}",
            styles["Normal"]
        )
    )

    if contributions is not None:

        elements.append(Spacer(1, 15))

        elements.append(
            Paragraph(
                "Principales contributions SHAP",
                styles["Heading2"]
            )
        )

        lignes_shap = [["Variable", "Contribution"]]

        for _, ligne in contributions.head(5).iterrows():

            lignes_shap.append([
                str(ligne["Variable"]),
                fmt_dt(ligne["Contribution"])
            ])

        elements.append(
            Table(
                lignes_shap,
                colWidths=[280, 190],
                style=TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0),
                     colors.HexColor(BLEU_MARINE)),
                    ("TEXTCOLOR", (0, 0), (-1, 0),
                     colors.white),
                    ("GRID", (0, 0), (-1, -1),
                     0.4, colors.lightgrey)
                ])
            )
        )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            "Cette estimation est indicative et repose "
            "sur les prix affichés dans les annonces. "
            "Elle ne constitue pas une expertise automobile.",
            styles["Normal"]
        )
    )

    document.build(elements)

    buffer.seek(0)

    return buffer.getvalue()


# ==========================================================
# 7. PAGE ACCUEIL
# ==========================================================

def page_accueil():

    st.title("🚘 AutoPredict TN V3")

    st.subheader(
        "Estimation intelligente des prix automobiles"
    )

    st.write(
        "Une solution de Machine Learning dédiée "
        "aux annonces automobiles du marché tunisien."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Véhicules", len(df))

    c2.metric("Catégories de marques", df["marque"].nunique())

    c3.metric("Coefficient R²", f"{metadata['r2']:.3f}")

    c4.metric("MAE", fmt_dt(metadata["mae"]))

    st.success(
        "Version V3 : localisation corrigée et "
        "modèle XGBoost optimisé."
    )

    st.divider()

    gauche, droite = st.columns(2)

    with gauche:

        st.subheader("Distribution des prix")

        fig = px.histogram(
            df,
            x="prix",
            nbins=40,
            color_discrete_sequence=[BLEU],
            template="plotly_white",
            labels={"prix": "Prix (DT)"}
        )

        fig.add_vline(
            x=df["prix"].median(),
            line_dash="dash",
            annotation_text="Médiane"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with droite:

        st.subheader("Répartition par gamme")

        repartition = (
            df["gamme"]
            .value_counts(sort=False)
            .reset_index()
        )

        repartition.columns = ["Gamme", "Nombre"]

        fig = px.pie(
            repartition,
            names="Gamme",
            values="Nombre",
            hole=0.45,
            color_discrete_sequence=[
                BLEU, "#72B7B2", ORANGE, BLEU_MARINE
            ]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.info(
        "AutoPredict TN fournit des estimations "
        "indicatives et non des prix de transaction garantis."
    )


# ==========================================================
# 8. PAGE PREDICTION
# ==========================================================

def page_prediction():

    st.title("Estimation du prix automobile")

    st.caption(
        "Renseignez les caractéristiques du véhicule."
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        marque = st.selectbox(
            "Marque",
            options_categorie("marque")
        )

        modeles_disponibles = sorted(
            df.loc[df["marque"] == marque, "modele"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        modele = st.selectbox(
            "Modèle",
            modeles_disponibles or ["inconnu"]
        )

        annee = st.number_input(
            "Année de fabrication",
            min_value=1950,
            max_value=int(ANNEE_REFERENCE),
            value=2020,
            step=1
        )

        kilometrage = st.number_input(
            "Kilométrage total (km)",
            min_value=0,
            max_value=1000000,
            value=100000,
            step=1000
        )

    with c2:

        carburant = st.selectbox(
            "Carburant",
            options_categorie("carburant")
        )

        transmission = st.selectbox(
            "Transmission",
            options_categorie("transmission")
        )

        puissance = st.number_input(
            "Puissance fiscale (CV)",
            min_value=1,
            max_value=30,
            value=7,
            step=1
        )

        cylindree = st.selectbox(
            "Cylindrée",
            options_categorie("cylindree")
        )

    with c3:

        couleur = st.selectbox(
            "Couleur",
            options_categorie("couleur")
        )

        localisation = st.selectbox(
            "Localisation",
            options_categorie("localisation")
        )

        etat = st.selectbox(
            "État du véhicule",
            options_categorie("etat")
        )

        carrosserie = st.selectbox(
            "Carrosserie",
            options_categorie("carrosserie")
        )

    # Feature Engineering automatique

    age = ANNEE_REFERENCE - annee

    km_par_an = kilometrage / max(age, 1)

    st.divider()

    c1, c2 = st.columns(2)

    c1.metric("Âge calculé", f"{age} ans")

    c2.metric(
        "Kilométrage annuel calculé",
        f"{km_par_an:,.0f} km/an"
    )

    st.caption(
        f"Année de référence du modèle : {ANNEE_REFERENCE}."
    )

    entree = {
        "marque": marque,
        "modele": modele,
        "age_voiture": age,
        "kilometrage": kilometrage,
        "km_par_an": km_par_an,
        "carburant": carburant,
        "transmission": transmission,
        "puissance_fiscale": puissance,
        "cylindree": cylindree,
        "couleur": couleur,
        "localisation": localisation,
        "etat": etat,
        "carrosserie": carrosserie
    }

    if st.button(
        "Estimer le prix",
        type="primary",
        use_container_width=True
    ):

        try:

            prix = predire(entree)

            st.session_state["prediction_v3"] = {
                "entree": entree.copy(),
                "prix": prix
            }

        except Exception as e:

            st.session_state.pop("prediction_v3", None)

            st.error(f"Erreur de prédiction : {e}")

    resultat = st.session_state.get("prediction_v3")

    if resultat is None:
        return

    if resultat["entree"] != entree:

        st.info(
            "Les caractéristiques ont changé. "
            "Cliquez à nouveau sur Estimer le prix."
        )

        return

    prix = resultat["prix"]

    st.markdown(
        f"""
        <div class="resultat-prix">
            <p>Prix estimé par XGBoost V3</p>
            <h1 style="color:white !important;">
                {fmt_dt(prix)}
            </h1>
            <p>Gamme {identifier_gamme(prix)}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption(
        f"MAE mesurée sur le test : "
        f"{fmt_dt(metadata['mae'])}. "
        "Cette erreur moyenne ne constitue pas "
        "un intervalle de prédiction."
    )

    # Comparaison avec les annonces similaires

    similaires = df[
        (df["marque"] == marque)
        & (df["modele"] == modele)
    ]

    if len(similaires) > 0:

        st.subheader("Comparaison avec les annonces disponibles")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Annonces similaires",
            len(similaires)
        )

        c2.metric(
            "Prix médian observé",
            fmt_dt(similaires["prix"].median())
        )

        c3.metric(
            "Prix estimé",
            fmt_dt(prix)
        )

        st.caption(
            "Comparaison descriptive pour la même "
            "marque et le même modèle, toutes années confondues."
        )

    # Intelligence artificielle explicable

    st.divider()

    st.subheader("Pourquoi ce prix ? — Explainable AI")

    contributions = None

    try:

        valeurs_shap, noms = expliquer_prediction(entree)

        reconstruction = float(
            np.asarray(valeurs_shap.base_values).reshape(-1)[0]
            + valeurs_shap.values[0].sum()
        )

        if not np.isclose(
            reconstruction, prix, rtol=1e-4, atol=1
        ):

            raise ValueError(
                "Les contributions SHAP ne correspondent "
                "pas à la prédiction."
            )

        shap.plots.waterfall(
            valeurs_shap[0],
            max_display=12,
            show=False
        )

        fig = plt.gcf()

        fig.set_size_inches(12, 7)

        st.pyplot(fig)

        plt.close(fig)

        contributions = pd.DataFrame({

            "Variable": noms,

            "Contribution": valeurs_shap.values[0]

        })

        contributions["Importance"] = (
            contributions["Contribution"].abs()
        )

        contributions = contributions.sort_values(
            "Importance",
            ascending=False
        )

        st.dataframe(
            contributions[
                ["Variable", "Contribution"]
            ].head(10).round(2),
            use_container_width=True
        )

        st.caption(
            "Les contributions positives augmentent "
            "la prédiction, les contributions négatives "
            "la diminuent. Les variables sont représentées "
            "après prétraitement."
        )

    except Exception as e:

        st.warning(f"Explication SHAP indisponible : {e}")

    # Exportation PDF

    st.divider()

    st.subheader("Exporter votre estimation")

    rapport_pdf = generer_pdf(
        entree,
        prix,
        contributions
    )

    st.download_button(

        label="Télécharger le rapport PDF",

        data=rapport_pdf,

        file_name="AutoPredict_TN_Estimation.pdf",

        mime="application/pdf",

        use_container_width=True
    )


# ==========================================================
# 9. PAGE ANALYSE DU MARCHE
# ==========================================================

def page_analyse():

    st.title("Analyse du marché automobile")

    c1, c2, c3 = st.columns(3)

    with c1:

        marques = st.multiselect(
            "Marques",
            options_categorie("marque")
        )

    with c2:

        gammes = st.multiselect(
            "Gammes automobiles",
            [
                "Économique",
                "Intermédiaire",
                "Premium",
                "Luxe"
            ]
        )

    with c3:

        regions = st.multiselect(
            "Localisations",
            options_categorie("localisation")
        )

    data = df.copy()

    if marques:
        data = data[data["marque"].isin(marques)]

    if gammes:
        data = data[data["gamme"].isin(gammes)]

    if regions:
        data = data[data["localisation"].isin(regions)]

    if data.empty:

        st.warning(
            "Aucune annonce ne correspond aux filtres."
        )

        return

    c1, c2, c3 = st.columns(3)

    c1.metric("Véhicules", len(data))

    c2.metric(
        "Prix moyen",
        fmt_dt(data["prix"].mean())
    )

    c3.metric(
        "Prix médian",
        fmt_dt(data["prix"].median())
    )

    onglets = st.tabs([
        "Prix par marque",
        "Localisation",
        "Corrélations",
        "Données"
    ])

    with onglets[0]:

        fig = px.box(
            data,
            x="marque",
            y="prix",
            color="marque",
            template="plotly_white",
            labels={
                "marque": "Marque",
                "prix": "Prix (DT)"
            }
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        medianes = (
            data.groupby("marque")["prix"]
            .median()
            .sort_values(ascending=False)
            .reset_index()
        )

        fig = px.bar(
            medianes,
            x="marque",
            y="prix",
            template="plotly_white",
            color_discrete_sequence=[BLEU],
            title="Prix médian par marque"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with onglets[1]:

        repartition = (
            data["localisation"]
            .value_counts()
            .reset_index()
        )

        repartition.columns = [
            "Localisation", "Nombre"
        ]

        fig = px.bar(
            repartition,
            x="Localisation",
            y="Nombre",
            color_discrete_sequence=[BLEU],
            template="plotly_white",
            title="Répartition géographique des annonces"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with onglets[2]:

        colonnes_num = [
            "prix",
            "age_voiture",
            "kilometrage",
            "km_par_an",
            "puissance_fiscale"
        ]

        correlation = data[colonnes_num].corr()

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with onglets[3]:

        st.dataframe(
            data,
            use_container_width=True
        )

        st.download_button(

            "Télécharger les données filtrées",

            data=data.to_csv(
                index=False
            ).encode("utf-8-sig"),

            file_name="AutoPredict_Donnees_V3.csv",

            mime="text/csv"
        )


# ==========================================================
# 10. PAGE PERFORMANCES
# ==========================================================

def page_performances():

    st.title("Performances et intelligence artificielle")

    st.subheader(NOM_MODELE)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("R²", f"{metadata['r2']:.3f}")

    c2.metric("MAE", fmt_dt(metadata["mae"]))

    c3.metric("RMSE", fmt_dt(metadata["rmse"]))

    c4.metric(
        "MAPE",
        f"{metadata['mape']:.2f} %"
    )

    st.divider()

    onglets = st.tabs([
        "Comparaison des modèles",
        "Performances par gamme",
        "Explainable AI",
        "Audit scientifique"
    ])

    # Comparaison des modeles

    with onglets[0]:

        performances = charger_tableau(
            "performances_v3.csv"
        )

        if not performances.empty:

            st.dataframe(
                performances.round(3),
                use_container_width=True
            )

            metrique = st.selectbox(
                "Métrique",
                ["MAE", "RMSE", "R2", "MAPE"]
            )

            fig = px.bar(
                performances,
                x="Modele",
                y=metrique,
                color="Modele",
                text_auto=".2f",
                template="plotly_white"
            )

            fig.update_layout(showlegend=False)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        chemin = (
            FIGURES_DIR
            / "v3_final_prix_reels_predits.png"
        )

        if chemin.exists():

            st.image(
                str(chemin),
                caption="Prix observés et prix prédits"
            )

    # Performances par gamme

    with onglets[1]:

        gammes = charger_tableau(
            "performances_gammes_v3.csv"
        )

        if not gammes.empty:

            st.dataframe(
                gammes.round(2),
                use_container_width=True
            )

            colonne_gamme = gammes.columns[0]

            fig = px.bar(
                gammes,
                x=colonne_gamme,
                y=[
                    "Prix_reel_moyen",
                    "Prix_predit_moyen"
                ],
                barmode="group",
                color_discrete_sequence=[
                    BLEU, ORANGE
                ],
                template="plotly_white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            fig = px.bar(
                gammes,
                x=colonne_gamme,
                y="MAE",
                text_auto=".0f",
                color_discrete_sequence=[BLEU],
                template="plotly_white",
                title="MAE par gamme automobile"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.warning(
            "Le segment luxe contient seulement trois "
            "observations de test. Ses résultats doivent "
            "être interprétés avec prudence."
        )

    # Explainable AI

    with onglets[2]:

        st.subheader("Permutation Importance")

        importance = charger_tableau(
            "importance_variables_v3.csv"
        )

        if not importance.empty:

            importance = importance.sort_values(
                "Importance",
                ascending=True
            )

            fig = px.bar(
                importance,
                x="Importance",
                y="Variable",
                orientation="h",
                error_x="Ecart_type",
                color_discrete_sequence=[BLEU],
                template="plotly_white"
            )

            fig.update_xaxes(
                title="Augmentation de la MAE (DT)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Importance globale SHAP")

        importance_shap = charger_tableau(
            "shap_importance_v3.csv"
        )

        if not importance_shap.empty:

            importance_shap = (
                importance_shap
                .nlargest(15, "Importance_SHAP")
                .sort_values("Importance_SHAP")
            )

            fig = px.bar(
                importance_shap,
                x="Importance_SHAP",
                y="Variable",
                orientation="h",
                color_discrete_sequence=["#FF0051"],
                template="plotly_white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        chemin = FIGURES_DIR / "v3_final_shap_beeswarm.png"

        if chemin.exists():

            st.image(
                str(chemin),
                caption="Direction des contributions SHAP"
            )

    # Audit scientifique

    with onglets[3]:

        st.subheader("Correction de la localisation")

        c1, c2, c3 = st.columns(3)

        c1.metric("Anomalies V2", 70)

        c2.metric(
            "Catégories voitures restantes",
            int(df["localisation"].eq("voitures").sum())
        )

        c3.metric("Observations conservées", len(df))

        st.write(
            "SHAP a permis de détecter une anomalie "
            "dans l'extraction des localisations. "
            "La catégorie artificielle « voitures » "
            "a été corrigée à partir des URLs des annonces."
        )

        chemin = (
            FIGURES_DIR
            / "correction_localisation_v3.png"
        )

        if chemin.exists():
            st.image(str(chemin))

        chemin = (
            FIGURES_DIR
            / "v3_final_comparaison_performances.png"
        )

        if chemin.exists():
            st.image(str(chemin))

        st.info(
            "Le modèle corrigé conserve la localisation "
            "géographique et n'exploite plus la catégorie "
            "artificielle précédemment détectée."
        )

        st.warning(
            "L'ensemble de test a été consulté durant "
            "l'amélioration du projet. Une validation "
            "indépendante sur de nouvelles annonces "
            "reste nécessaire."
        )


# ==========================================================
# 11. NAVIGATION
# ==========================================================

PAGES = {

    "Accueil": page_accueil,

    "Prédiction du prix": page_prediction,

    "Analyse du marché": page_analyse,

    "Performances et IA": page_performances

}

st.sidebar.title("🚘 AutoPredict TN")

st.sidebar.caption("Version 3.0")

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    list(PAGES.keys())
)

st.sidebar.divider()

st.sidebar.success(
    "Localisations corrigées"
)

st.sidebar.caption(
    "XGBoost • SHAP • Machine Learning"
)

st.sidebar.caption(
    "Marché automobile tunisien"
)

st.sidebar.markdown(
    "**Réalisé par : Ala Bouzidi**"
)

PAGES[page]()
