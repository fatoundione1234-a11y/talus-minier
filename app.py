import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

st.set_page_config(page_title="Dashboard Talus Minier", layout="wide")
st.title("⛏️ Dashboard - Stabilité des Talus (IA Random Forest)")

# ── Chargement ──────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader("📂 Charger le fichier Excel", type=["xlsx"])

if uploaded_file is not None:
    try:
        df = pd.read_excel(uploaded_file, sheet_name="dataset_ml")
    except Exception as e:
        st.error(f"Erreur lors du chargement : {e}")
        st.stop()

    st.subheader("📊 Aperçu des données")
    st.dataframe(df)

    # ── Vérification colonnes ────────────────────────────────────────────────
    required_cols = ['id', 'id_talus', 'stabilite', 'lithologie',
                     'angle', 'hauteur', 'cohesion', 'angle_frottement', 'RQD', 'GSI']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        st.error(f"Colonnes manquantes : {missing}")
        st.stop()

    # ── Prétraitement ────────────────────────────────────────────────────────
    df = df.copy()
    le = LabelEncoder()
    df['lithologie'] = le.fit_transform(df['lithologie'])

    FEATURE_COLS = ['hauteur', 'angle', 'cohesion', 'angle_frottement', 'RQD', 'GSI', 'lithologie']
    X = df[FEATURE_COLS]
    y = df['stabilite']

    # ── Modèle ───────────────────────────────────────────────────────────────
    @st.cache_resource
    def train_model(data_hash):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        clf.fit(X_train, y_train)
        report = classification_report(y_test, clf.predict(X_test), output_dict=True)
        return clf, report

    model, report = train_model(X.to_json())

    # ── Métriques ────────────────────────────────────────────────────────────
    st.subheader("📋 Performance du modèle (sur 20% test)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{report['accuracy']:.2%}")
    c2.metric("Précision (moy.)", f"{report['macro avg']['precision']:.2%}")
    c3.metric("Rappel (moy.)", f"{report['macro avg']['recall']:.2%}")

    # ── Importance des variables ─────────────────────────────────────────────
    st.subheader("📈 Importance des variables")
    feat_series = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    feat_series.plot(kind='bar', ax=ax, color='steelblue')
    ax.set_ylabel("Importance")
    ax.set_title("Importance des variables (Random Forest)")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    st.pyplot(fig)

    # ── Scatter Angle vs Stabilité ───────────────────────────────────────────
    st.subheader("📉 Relation Angle vs Stabilité")
    fig2, ax2 = plt.subplots(figsize=(7, 4))
    colors = df['stabilite'].map({1: 'green', 0: 'red'})
    ax2.scatter(df['angle'], df['stabilite'], c=colors, alpha=0.6, edgecolors='k', linewidths=0.4)
    ax2.set_xlabel("Angle (°)")
    ax2.set_ylabel("Stabilité (1=stable, 0=instable)")
    ax2.set_title("Angle vs Stabilité")
    ax2.legend(handles=[Patch(facecolor='green', label='Stable'),
                        Patch(facecolor='red',   label='Instable')])
    plt.tight_layout()
    st.pyplot(fig2)

    # ── Prédiction ───────────────────────────────────────────────────────────
    st.subheader("🤖 Prédiction d'un talus")
    col1, col2, col3 = st.columns(3)
    with col1:
        hauteur          = st.slider("Hauteur (m)", 10, 100, 50)
        angle            = st.slider("Angle (°)", 30, 80, 55)
    with col2:
        cohesion         = st.slider("Cohésion (kPa)", 5, 50, 20)
        angle_frottement = st.slider("Angle de frottement (°)", 20, 50, 35)
    with col3:
        RQD = st.slider("RQD (%)", 10, 100, 60)
        GSI = st.slider("GSI", 10, 100, 50)

    lithologie = st.selectbox("Lithologie", le.classes_)

    if st.button("Prédire"):
        litho_encoded = le.transform([lithologie])[0]
        new_data = pd.DataFrame(
            [[hauteur, angle, cohesion, angle_frottement, RQD, GSI, litho_encoded]],
            columns=FEATURE_COLS
        )
        prediction = model.predict(new_data)[0]
        proba      = model.predict_proba(new_data)[0]

        if prediction == 1:
            st.success(f"✅ Talus **Stable** — confiance : {max(proba):.1%}")
        else:
            st.error(f"⚠️ Talus **Instable** — confiance : {max(proba):.1%}")

        st.progress(float(proba[1]), text=f"Probabilité de stabilité : {proba[1]:.1%}")
