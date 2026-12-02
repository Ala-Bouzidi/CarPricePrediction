
import json
from pathlib import Path
from io import BytesIO
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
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
    page_title="AutoPredict TN",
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
    color: #17365D;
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

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #17365D;
}

.stButton > button {
    background-color: #17365D;
    color: white;
    border-radius: 8px;
    padding: 10px 25px;
    border: none;
}

.stButton > button:hover {
    background-color: #3276B5;
    color: white;
}

.resultat-prix {
    background-color: #17365D;
    color: white;
    padding: 30px;
    border-radius: 14px;
    text-align: center;
    margin: 15px 0;
}

.resultat-prix h1 {
    color: white !important;
    font-size: 48px;
}

.resultat-prix p {
    color: white !important;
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

    st.error(f"Erreur de chargement des ressources : {e}")
    st.stop()


FEATURES = metadata["variables"]

ANNEE_REFERENCE = metadata.get(
    "annee_reference", 2026
)

NOM_MODELE = "XGBoost optimisé"

if not set(FEATURES).issubset(df.columns):

    st.error(
        "Les ressources nécessaires au modèle "
        "ne sont pas compatibles."
    )

    st.stop()

# Verification interne de la qualite des donnees

if df["localisation"].astype(str).str.strip().str.lower().eq(
    "voitures"
).any():

    st.error(
        "Les données disponibles ne sont pas valides."
    )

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

        raise ValueError(
            "Le prix calculé est non valide."
        )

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

    if colonne == "localisation":

        options = [
            v for v in options
            if v.lower().strip() != "voitures"
        ]

    return options or ["inconnu"]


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
            "AutoPredict TN",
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

    elements.append(
        Paragraph(
            "Caractéristiques du véhicule",
            styles["Heading2"]
        )
    )

    noms_champs = {

        "marque": "Marque",
        "modele": "Modèle",
        "age_voiture": "Âge du véhicule",
        "kilometrage": "Kilométrage",
        "km_par_an": "Kilométrage annuel",
        "carburant": "Carburant",
        "transmission": "Transmission",
        "puissance_fiscale": "Puissance fiscale",
        "cylindree": "Cylindrée",
        "couleur": "Couleur",
        "localisation": "Localisation",
        "etat": "État du véhicule",
        "carrosserie": "Carrosserie"

    }

    lignes = [["Caractéristique", "Valeur"]]

    for cle, valeur in entree.items():

        if isinstance(valeur, (float, np.floating)):

            valeur = round(float(valeur), 2)

        lignes.append([
            noms_champs.get(cle, cle),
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
         [
             colors.white,
             colors.HexColor(BLEU_CLAIR)
         ]),

        ("GRID", (0, 0), (-1, -1),
         0.4, colors.lightgrey),

        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),

        ("TOPPADDING", (0, 0), (-1, -1), 8),

        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")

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
            f"Modèle prédictif : {NOM_MODELE}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"Coefficient R2 : {metadata['r2']:.3f}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"MAE : {fmt_dt(metadata['mae'])}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"RMSE : {fmt_dt(metadata['rmse'])}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"MAPE : {metadata['mape']:.2f} %",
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

            contribution = float(ligne["Contribution"])

            signe = "+" if contribution > 0 else ""

            lignes_shap.append([
                str(ligne["Variable"]),
                f"{signe}{fmt_dt(contribution)}"
            ])

        tableau_shap = Table(
            lignes_shap,
            colWidths=[280, 190],
            repeatRows=1
        )

        tableau_shap.setStyle(TableStyle([

            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor(BLEU_MARINE)),

            ("TEXTCOLOR", (0, 0), (-1, 0),
             colors.white),

            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [
                 colors.white,
                 colors.HexColor(BLEU_CLAIR)
             ]),

            ("GRID", (0, 0), (-1, -1),
             0.4, colors.lightgrey),

            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),

            ("TOPPADDING", (0, 0), (-1, -1), 7)

        ]))

        elements.append(tableau_shap)

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            "Cette estimation est indicative et repose "
            "sur les prix affichés dans les annonces automobiles. "
            "Elle ne constitue pas une expertise automobile "
            "ni une garantie de prix de transaction.",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 15))

    elements.append(
        Paragraph(
            "AutoPredict TN — Machine Learning & Explainable AI",
            styles["Italic"]
        )
    )

    document.build(elements)

    buffer.seek(0)

    return buffer.getvalue()


# ==========================================================
# 7. PAGE ACCUEIL
# ==========================================================

def page_accueil():

    st.title("🚘 AutoPredict TN")

    st.subheader(
        "Estimation intelligente des prix automobiles"
    )

    st.write(
        "AutoPredict TN est une solution de Machine Learning "
        "permettant d'estimer les prix des véhicules et "
        "d'explorer les tendances du marché automobile tunisien."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Véhicules analysés",
        len(df)
    )

    c2.metric(
        "Marques automobiles",
        df["marque"].nunique()
    )

    c3.metric(
        "Coefficient R²",
        f"{metadata['r2']:.3f}"
    )

    c4.metric(
        "Erreur moyenne MAE",
        fmt_dt(metadata["mae"])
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
            labels={
                "prix": "Prix (DT)"
            }
        )

        fig.add_vline(
            x=df["prix"].median(),
            line_dash="dash",
            line_color=ORANGE,
            annotation_text="Médiane"
        )

        fig.update_layout(
            yaxis_title="Nombre de véhicules",
            bargap=0.05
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

        repartition.columns = [
            "Gamme", "Nombre"
        ]

        fig = px.pie(
            repartition,
            names="Gamme",
            values="Nombre",
            hole=0.45,
            color_discrete_sequence=[
                BLEU,
                "#72B7B2",
                ORANGE,
                BLEU_MARINE
            ],
            template="plotly_white"
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    st.subheader("Découvrez les fonctionnalités")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("### 🎯 Estimation du prix")

        st.write(
            "Obtenez une estimation personnalisée "
            "à partir des caractéristiques du véhicule."
        )

    with c2:

        st.markdown("### 📊 Analyse du marché")

        st.write(
            "Explorez les prix, les marques, les gammes "
            "et les tendances géographiques."
        )

    with c3:

        st.markdown("### 🧠 Intelligence artificielle")

        st.write(
            "Comprenez les facteurs qui influencent "
            "les prédictions grâce aux méthodes SHAP."
        )

    st.info(
        "Les estimations sont indicatives et ne constituent "
        "pas des prix de transaction garantis."
    )


# ==========================================================
# 8. PAGE PREDICTION
# ==========================================================

def page_prediction():

    st.title("🎯 Estimation du prix automobile")

    st.caption(
        "Renseignez les caractéristiques de votre véhicule "
        "pour obtenir une estimation personnalisée."
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("#### Informations générales")

        marque = st.selectbox(
            "Marque",
            options_categorie("marque")
        )

        modeles_disponibles = sorted(
            df.loc[
                df["marque"].astype(str) == marque,
                "modele"
            ]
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

        st.markdown("#### Caractéristiques techniques")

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

        st.markdown("#### Informations complémentaires")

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

    # Calcul automatique des variables derivees

    age = ANNEE_REFERENCE - annee

    km_par_an = kilometrage / max(age, 1)

    st.divider()

    c1, c2 = st.columns(2)

    c1.metric(
        "Âge du véhicule",
        f"{age} ans"
    )

    c2.metric(
        "Kilométrage annuel",
        f"{km_par_an:,.0f} km/an".replace(",", " ")
    )

    st.caption(
        f"Année de référence du modèle : {ANNEE_REFERENCE}"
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

            with st.spinner("Calcul de votre estimation..."):

                prix = predire(entree)

                st.session_state["prediction"] = {

                    "entree": entree.copy(),
                    "prix": prix

                }

        except Exception as e:

            st.session_state.pop("prediction", None)

            st.error(f"Erreur de prédiction : {e}")

    resultat = st.session_state.get("prediction")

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

            <p>Prix estimé de votre véhicule</p>

            <h1>{fmt_dt(prix)}</h1>

            <p>Gamme {identifier_gamme(prix)}</p>

        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption(
        f"Erreur absolue moyenne mesurée sur le test : "
        f"{fmt_dt(metadata['mae'])}. "
        "Cette erreur moyenne ne constitue pas "
        "un intervalle de prédiction individuel."
    )

    # ------------------------------------------------------
    # Comparaison avec les annonces similaires
    # ------------------------------------------------------

    similaires = df[
        (df["marque"].astype(str) == marque)
        &
        (df["modele"].astype(str) == modele)
    ]

    if not similaires.empty:

        st.subheader(
            "📊 Comparaison avec les annonces similaires"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Annonces disponibles",
            len(similaires)
        )

        c2.metric(
            "Prix médian observé",
            fmt_dt(similaires["prix"].median())
        )

        c3.metric(
            "Votre estimation",
            fmt_dt(prix)
        )

        st.caption(
            "Comparaison descriptive des annonces de même "
            "marque et modèle, toutes années confondues."
        )

        fig = px.box(
            similaires,
            y="prix",
            points="all",
            color_discrete_sequence=[BLEU],
            template="plotly_white",
            labels={
                "prix": "Prix observés (DT)"
            },
            title="Positionnement de votre estimation"
        )

        fig.add_hline(
            y=prix,
            line_dash="dash",
            line_color=ORANGE,
            annotation_text="Votre estimation"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # ------------------------------------------------------
    # Explication individuelle SHAP
    # ------------------------------------------------------

    st.divider()

    st.subheader("🧠 Pourquoi ce prix ?")

    st.write(
        "L'intelligence artificielle explicable permet "
        "d'identifier les facteurs ayant contribué "
        "à l'estimation de votre véhicule."
    )

    contributions = None

    try:

        valeurs_shap, noms = expliquer_prediction(
            entree
        )

        reconstruction = float(

            np.asarray(
                valeurs_shap.base_values
            ).reshape(-1)[0]

            + valeurs_shap.values[0].sum()

        )

        if not np.isclose(
            reconstruction,
            prix,
            rtol=1e-4,
            atol=1
        ):

            raise ValueError(
                "Les contributions ne correspondent "
                "pas à la prédiction."
            )

        shap.plots.waterfall(
            valeurs_shap[0],
            max_display=12,
            show=False
        )

        fig = plt.gcf()

        fig.set_size_inches(12, 7)

        plt.tight_layout()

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

        st.markdown(
            "#### Principaux facteurs de l'estimation"
        )

        top_contributions = (
            contributions.head(10).copy()
        )

        top_contributions["Influence"] = np.where(

            top_contributions["Contribution"] >= 0,

            "Augmentation du prix",

            "Diminution du prix"

        )

        top_contributions = (
            top_contributions
            .sort_values("Contribution")
        )

        fig = px.bar(

            top_contributions,

            x="Contribution",

            y="Variable",

            color="Influence",

            orientation="h",

            color_discrete_map={

                "Augmentation du prix": "#269568",

                "Diminution du prix": "#D9534F"

            },

            template="plotly_white",

            labels={

                "Contribution": "Contribution au prix (DT)",

                "Variable": "Caractéristique"

            }

        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(

            contributions[
                ["Variable", "Contribution"]
            ].head(10).round(2),

            use_container_width=True,

            hide_index=True

        )

        st.caption(
            "Les contributions positives augmentent "
            "le prix estimé, tandis que les contributions "
            "négatives le diminuent. Ces contributions "
            "expliquent le comportement du modèle "
            "et ne représentent pas des effets causaux."
        )

    except Exception as e:

        st.warning(
            f"Explication SHAP indisponible : {e}"
        )

    # ------------------------------------------------------
    # Exportation PDF
    # ------------------------------------------------------

    st.divider()

    st.subheader("📄 Exporter votre estimation")

    try:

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

    except Exception as e:

        st.warning(
            f"Impossible de générer le rapport PDF : {e}"
        )


# ==========================================================
# 9. PAGE ANALYSE DU MARCHE
# ==========================================================

def page_analyse():

    st.title("📊 Analyse du marché automobile")

    st.write(
        "Explorez les caractéristiques, les prix "
        "et les tendances des annonces automobiles."
    )

    st.subheader("Filtres")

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

    minimum = int(df["prix"].min())

    maximum = int(df["prix"].max())

    if minimum < maximum:

        intervalle_prix = st.slider(

            "Intervalle de prix (DT)",

            min_value=minimum,

            max_value=maximum,

            value=(minimum, maximum)

        )

    else:

        intervalle_prix = (minimum, maximum)

    data = df.copy()

    if marques:

        data = data[data["marque"].isin(marques)]

    if gammes:

        data = data[data["gamme"].isin(gammes)]

    if regions:

        data = data[data["localisation"].isin(regions)]

    data = data[
        data["prix"].between(
            intervalle_prix[0],
            intervalle_prix[1]
        )
    ]

    if data.empty:

        st.warning(
            "Aucune annonce ne correspond aux filtres."
        )

        return

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Véhicules",
        len(data)
    )

    c2.metric(
        "Prix moyen",
        fmt_dt(data["prix"].mean())
    )

    c3.metric(
        "Prix médian",
        fmt_dt(data["prix"].median())
    )

    c4.metric(
        "Prix maximum",
        fmt_dt(data["prix"].max())
    )

    st.divider()

    onglets = st.tabs([

        "Prix par marque",

        "Localisation",

        "Caractéristiques",

        "Corrélations",

        "Données"

    ])

    # ------------------------------------------------------
    # Prix par marque
    # ------------------------------------------------------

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

            },

            title="Distribution des prix par marque"

        )

        fig.update_layout(
            showlegend=False,
            xaxis_tickangle=-45
        )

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

            title="Prix médian par marque",

            labels={

                "marque": "Marque",

                "prix": "Prix médian (DT)"

            }

        )

        fig.update_layout(
            xaxis_tickangle=-45
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # ------------------------------------------------------
    # Localisation geographique
    # ------------------------------------------------------

    with onglets[1]:

        repartition = (

            data["localisation"]

            .value_counts()

            .reset_index()

        )

        repartition.columns = [

            "Localisation",
            "Nombre"

        ]

        fig = px.bar(

            repartition,

            x="Localisation",

            y="Nombre",

            color_discrete_sequence=[BLEU],

            template="plotly_white",

            title="Répartition géographique des annonces"

        )

        fig.update_layout(
            xaxis_tickangle=-45
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        prix_regions = (

            data.groupby("localisation")["prix"]

            .median()

            .sort_values(ascending=False)

            .reset_index()

        )

        fig = px.bar(

            prix_regions,

            x="localisation",

            y="prix",

            color_discrete_sequence=[ORANGE],

            template="plotly_white",

            title="Prix médian par localisation",

            labels={

                "localisation": "Localisation",

                "prix": "Prix médian (DT)"

            }

        )

        fig.update_layout(
            xaxis_tickangle=-45
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Les différences de prix entre localisations "
            "peuvent également refléter les caractéristiques "
            "des véhicules disponibles dans chaque région."
        )

    # ------------------------------------------------------
    # Caracteristiques automobiles
    # ------------------------------------------------------

    with onglets[2]:

        variable = st.selectbox(

            "Caractéristique à analyser",

            [

                "carburant",

                "transmission",

                "carrosserie",

                "etat",

                "couleur"

            ],

            format_func=lambda x: {

                "carburant": "Carburant",

                "transmission": "Transmission",

                "carrosserie": "Carrosserie",

                "etat": "État",

                "couleur": "Couleur"

            }.get(x, x)

        )

        fig = px.box(

            data,

            x=variable,

            y="prix",

            color=variable,

            template="plotly_white",

            title="Distribution des prix par caractéristique",

            labels={

                "prix": "Prix (DT)"

            }

        )

        fig.update_layout(
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        c1, c2 = st.columns(2)

        with c1:

            fig = px.scatter(

                data,

                x="age_voiture",

                y="prix",

                color="gamme",

                template="plotly_white",

                title="Relation entre âge et prix",

                labels={

                    "age_voiture": "Âge (ans)",

                    "prix": "Prix (DT)",

                    "gamme": "Gamme"

                }

            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with c2:

            fig = px.scatter(

                data,

                x="kilometrage",

                y="prix",

                color="gamme",

                template="plotly_white",

                title="Relation entre kilométrage et prix",

                labels={

                    "kilometrage": "Kilométrage (km)",

                    "prix": "Prix (DT)",

                    "gamme": "Gamme"

                }

            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    # ------------------------------------------------------
    # Matrice de correlation
    # ------------------------------------------------------

    with onglets[3]:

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

            aspect="auto",

            title="Matrice de corrélation"

        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Les coefficients de corrélation mesurent "
            "les associations linéaires entre variables."
        )

    # ------------------------------------------------------
    # Consultation et exportation des donnees
    # ------------------------------------------------------

    with onglets[4]:

        st.subheader(
            "Annonces correspondant aux filtres"
        )

        st.dataframe(

            data,

            use_container_width=True,

            hide_index=True

        )

        st.download_button(

            "Télécharger les données filtrées",

            data=data.to_csv(
                index=False
            ).encode("utf-8-sig"),

            file_name="AutoPredict_TN_Donnees.csv",

            mime="text/csv"

        )


# ==========================================================
# 10. PAGE PERFORMANCES ET IA
# ==========================================================

def page_performances():

    st.title(
        "🧠 Performances et intelligence artificielle"
    )

    st.subheader("Modèle prédictif : XGBoost optimisé")

    st.write(
        "Évaluation des performances prédictives et "
        "interprétation des principaux facteurs "
        "influençant le prix automobile."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Coefficient R²",
        f"{metadata['r2']:.3f}"
    )

    c2.metric(
        "MAE",
        fmt_dt(metadata["mae"])
    )

    c3.metric(
        "RMSE",
        fmt_dt(metadata["rmse"])
    )

    c4.metric(
        "MAPE",
        f"{metadata['mape']:.2f} %"
    )

    st.divider()

    c1, c2, c3 = st.columns(3)

    c1.metric(

        "Ensemble d'entraînement",

        metadata.get("nombre_train", 507)

    )

    c2.metric(

        "Ensemble de test",

        metadata.get("nombre_test", 127)

    )

    c3.metric(

        "Variables explicatives",

        len(FEATURES)

    )

    st.divider()

    onglets = st.tabs([

        "Comparaison des performances",

        "Performances par gamme",

        "Analyse des erreurs",

        "Explainable AI"

    ])

    # ------------------------------------------------------
    # Comparaison finale des performances
    # ------------------------------------------------------

    with onglets[0]:

        performances = charger_tableau(
            "performances_v3.csv"
        )

        if not performances.empty:

            performances = performances[

                performances["Modele"].isin([

                    "Baseline",

                    "XGBoost V3 optimise"

                ])

            ].copy()

            performances["Modele"] = (

                performances["Modele"].replace({

                    "Baseline": "Modèle de référence",

                    "XGBoost V3 optimise": "XGBoost optimisé"

                })

            )

        if not performances.empty:

            st.subheader(
                "Comparaison avec le modèle de référence"
            )

            st.dataframe(

                performances.round(3),

                use_container_width=True,

                hide_index=True

            )

            metrique = st.selectbox(

                "Métrique à comparer",

                ["MAE", "RMSE", "R2", "MAPE"]

            )

            fig = px.bar(

                performances,

                x="Modele",

                y=metrique,

                color="Modele",

                text_auto=".2f",

                template="plotly_white",

                color_discrete_map={

                    "Modèle de référence": "#969696",

                    "XGBoost optimisé": BLEU

                }

            )

            fig.update_layout(
                showlegend=False
            )

            fig.update_traces(
                textposition="outside"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            amelioration = metadata.get(
                "amelioration_mae_baseline"
            )

            if amelioration is not None:

                st.success(

                    f"Réduction de la MAE de "
                    f"{amelioration:.2f} % "
                    "par rapport au modèle de référence."

                )

        # Visualisation interactive prix observes / predits

        predictions = charger_tableau(
            "predictions_test_v3.csv"
        )

        if not predictions.empty:

            st.subheader(
                "Prix observés et prix prédits"
            )

            fig = px.scatter(

                predictions,

                x="prix_reel",

                y="prix_predit",

                color="gamme",

                template="plotly_white",

                labels={

                    "prix_reel": "Prix observé (DT)",

                    "prix_predit": "Prix prédit (DT)",

                    "gamme": "Gamme"

                }

            )

            minimum = min(

                predictions["prix_reel"].min(),

                predictions["prix_predit"].min()

            )

            maximum = max(

                predictions["prix_reel"].max(),

                predictions["prix_predit"].max()

            )

            fig.add_shape(

                type="line",

                x0=minimum,

                y0=minimum,

                x1=maximum,

                y1=maximum,

                line=dict(

                    color="red",

                    dash="dash"

                )

            )

            fig.update_layout(
                height=550
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "La diagonale représente une prédiction "
                "parfaite. Plus un point est proche de "
                "cette diagonale, plus l'estimation est précise."
            )

    # ------------------------------------------------------
    # Performances par gamme
    # ------------------------------------------------------

    with onglets[1]:

        gammes = charger_tableau(
            "performances_gammes_v3.csv"
        )

        if not gammes.empty:

            colonne_gamme = gammes.columns[0]

            st.dataframe(

                gammes.round(2),

                use_container_width=True,

                hide_index=True

            )

            fig = px.bar(

                gammes,

                x=colonne_gamme,

                y=[

                    "Prix_reel_moyen",

                    "Prix_predit_moyen"

                ],

                barmode="group",

                color_discrete_sequence=[

                    BLEU,

                    ORANGE

                ],

                template="plotly_white",

                title="Prix moyens observés et prédits",

                labels={

                    colonne_gamme: "Gamme",

                    "value": "Prix moyen (DT)",

                    "variable": "Type de prix"

                }

            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            c1, c2 = st.columns(2)

            with c1:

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

            with c2:

                fig = px.bar(

                    gammes,

                    x=colonne_gamme,

                    y="MAPE",

                    text_auto=".2f",

                    color_discrete_sequence=[ORANGE],

                    template="plotly_white",

                    title="MAPE par gamme automobile"

                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        st.caption(
            "Les performances des gammes comportant "
            "peu d'observations doivent être interprétées "
            "avec prudence."
        )

    # ------------------------------------------------------
    # Analyse des erreurs
    # ------------------------------------------------------

    with onglets[2]:

        predictions = charger_tableau(
            "predictions_test_v3.csv"
        )

        if not predictions.empty:

            st.subheader(
                "Distribution des erreurs de prédiction"
            )

            fig = px.histogram(

                predictions,

                x="residu",

                nbins=30,

                color_discrete_sequence=[BLEU],

                template="plotly_white",

                labels={

                    "residu": "Résidu (DT)"

                }

            )

            fig.add_vline(

                x=0,

                line_dash="dash",

                line_color="red"

            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader(
                "Analyse des résidus"
            )

            fig = px.scatter(

                predictions,

                x="prix_predit",

                y="residu",

                color="gamme",

                template="plotly_white",

                labels={

                    "prix_predit": "Prix prédit (DT)",

                    "residu": "Résidu (DT)",

                    "gamme": "Gamme"

                }

            )

            fig.add_hline(

                y=0,

                line_dash="dash",

                line_color="red"

            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Un résidu positif correspond à une "
                "sous-estimation. Un résidu négatif "
                "correspond à une surestimation."
            )

    # ------------------------------------------------------
    # Explainable AI
    # ------------------------------------------------------

    with onglets[3]:

        st.subheader("Permutation Importance")

        st.write(
            "Cette méthode mesure l'augmentation de "
            "l'erreur prédictive lorsque les valeurs "
            "d'une variable sont mélangées."
        )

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

            fig.update_layout(
                height=550
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.divider()

        st.subheader("Importance globale SHAP")

        st.write(
            "Les valeurs SHAP permettent de mesurer "
            "la contribution des caractéristiques "
            "aux prédictions du modèle."
        )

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

                color_discrete_sequence=[BLEU_MARINE],

                template="plotly_white",

                labels={

                    "Importance_SHAP":
                        "Contribution absolue moyenne (DT)"

                }

            )

            fig.update_layout(
                height=550
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.divider()

        st.subheader(
            "Influence des caractéristiques sur le prix"
        )

        # Recalcul du Beeswarm pour afficher un titre neutre

        try:

            predictions = charger_tableau(
                "predictions_test_v3.csv"
            )

            if (
                not predictions.empty
                and set(FEATURES).issubset(predictions.columns)
            ):

                preprocessing, explainer, noms = (
                    charger_explainer()
                )

                X_shap = preprocessing.transform(
                    predictions[FEATURES]
                )

                if hasattr(X_shap, "toarray"):

                    X_shap = X_shap.toarray()

                X_shap = np.asarray(
                    X_shap,
                    dtype=float
                )

                valeurs_shap = explainer(X_shap)

                shap.plots.beeswarm(

                    valeurs_shap,

                    max_display=15,

                    show=False

                )

                fig = plt.gcf()

                fig.set_size_inches(12, 8)

                plt.xlabel(
                    "Impact sur le prix estimé (DT)"
                )

                plt.tight_layout()

                st.pyplot(fig)

                plt.close(fig)

        except Exception:

            st.info(
                "La visualisation SHAP globale "
                "est momentanément indisponible."
            )

        st.caption(
            "Les méthodes d'explicabilité décrivent "
            "le comportement du modèle prédictif. "
            "Elles ne démontrent pas des relations causales."
        )

    st.divider()

    st.caption(
        "Les performances présentées sont mesurées "
        "sur l'ensemble de test du projet. "
        "Une validation indépendante sur de nouvelles "
        "annonces reste nécessaire pour confirmer "
        "la capacité de généralisation du modèle."
    )


# ==========================================================
# 11. NAVIGATION
# ==========================================================

PAGES = {

    "🏠 Accueil": page_accueil,

    "🎯 Prédiction du prix": page_prediction,

    "📊 Analyse du marché": page_analyse,

    "🧠 Performances et IA": page_performances

}

st.sidebar.title("🚘 AutoPredict TN")

st.sidebar.caption(
    "Estimation intelligente des prix automobiles"
)

st.sidebar.divider()

page = st.sidebar.radio(

    "Navigation",

    list(PAGES.keys())

)

st.sidebar.divider()

st.sidebar.markdown(
    "### Technologies"
)

st.sidebar.markdown("""

- Python
- XGBoost
- Machine Learning
- Explainable AI
- Streamlit

""")

st.sidebar.divider()

st.sidebar.caption(
    "Marché automobile tunisien"
)

st.sidebar.markdown(
    "**Réalisé par : Ala Bouzidi**"
)

# ==========================================================
# 12. EXECUTION DE LA PAGE SELECTIONNEE
# ==========================================================

PAGES[page]()
