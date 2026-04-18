# Dashboard Talus Minier ⛏️

Application Streamlit de prédiction de la stabilité des talus miniers avec Random Forest.

## Fonctionnalités
- Chargement de données Excel (feuille `dataset_ml`)
- Entraînement automatique d'un modèle Random Forest
- Visualisation de l'importance des variables
- Graphique Angle vs Stabilité
- Prédiction interactive avec score de confiance

## Lancer en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Déployer sur Streamlit Cloud
1. Forker ce repo sur GitHub
2. Aller sur [share.streamlit.io](https://share.streamlit.io)
3. Connecter le repo → sélectionner `app.py`
4. Cliquer **Deploy**

## Données
Charger le fichier `dataset_talus_minier.xlsx` fourni dans le repo.  
Colonnes requises : `id`, `id_talus`, `hauteur`, `angle`, `cohesion`, `angle_frottement`, `RQD`, `GSI`, `lithologie`, `stabilite`
