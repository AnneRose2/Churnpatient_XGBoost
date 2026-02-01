import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle
import xgboost as xgb
from datetime import datetime
import json

# Configuration de la page
st.set_page_config(
    page_title="Patient Churn Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    /* Main Container */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Header Styles */
    .header-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        text-align: center;
    }
    
    .header-title {
        color: white;
        font-size: 3rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .header-subtitle {
        color: #e0e7ff;
        font-size: 1.2rem;
        margin-top: 0.5rem;
        font-weight: 300;
    }
    
    /* Card Styles */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        margin: 1rem 0;
        border-left: 5px solid #667eea;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
    }
    
    .metric-title {
        color: #4a5568;
        font-size: 0.9rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.5rem;
    }
    
    .metric-value {
        color: #667eea;
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
    }
    
    .metric-delta {
        color: #48bb78;
        font-size: 0.9rem;
        font-weight: 500;
    }
    
    /* Prediction Card */
    .prediction-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        margin: 2rem 0;
    }
    
    .prediction-high-risk {
        background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
    }
    
    .prediction-low-risk {
        background: linear-gradient(135deg, #30cfd0 0%, #330867 100%);
    }
    
    .prediction-title {
        font-size: 1.5rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    
    .prediction-value {
        font-size: 4rem;
        font-weight: 700;
        margin: 1rem 0;
    }
    
    .prediction-label {
        font-size: 1.2rem;
        font-weight: 500;
        opacity: 0.9;
    }
    
    /* Sidebar Styles */
    .css-1d391kg {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    [data-testid="stSidebar"] .element-container {
        color: white;
    }
    
    /* Input Styles */
    .stTextInput input, .stNumberInput input, .stSelectbox select {
        border-radius: 8px;
        border: 2px solid #e2e8f0;
        padding: 0.75rem;
        transition: border-color 0.3s ease;
    }
    
    .stTextInput input:focus, .stNumberInput input:focus, .stSelectbox select:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    /* Button Styles */
    .stButton button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        width: 100%;
    }
    
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Tab Styles */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        background-color: white;
        padding: 1rem;
        border-radius: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background-color: transparent;
        border-radius: 8px;
        color: #4a5568;
        font-weight: 600;
        padding: 0 2rem;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    /* Info Box */
    .info-box {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        border-left: 5px solid #667eea;
    }
    
    .info-box-title {
        color: #2d3748;
        font-weight: 600;
        font-size: 1.1rem;
        margin-bottom: 0.5rem;
    }
    
    .info-box-text {
        color: #4a5568;
        line-height: 1.6;
    }
    
    /* Feature Importance */
    .feature-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        display: flex;
        align-items: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
    }
    
    .feature-card:hover {
        transform: translateX(5px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    
    .feature-rank {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        width: 40px;
        height: 40px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        margin-right: 1rem;
    }
    
    .feature-name {
        flex: 1;
        font-weight: 600;
        color: #2d3748;
    }
    
    .feature-value {
        color: #667eea;
        font-weight: 700;
        font-size: 1.2rem;
    }
    
    /* Alert Styles */
    .alert-success {
        background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
        padding: 1rem;
        border-radius: 10px;
        color: #1a4d2e;
        font-weight: 500;
        margin: 1rem 0;
    }
    
    .alert-danger {
        background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 100%);
        padding: 1rem;
        border-radius: 10px;
        color: #7c2d12;
        font-weight: 500;
        margin: 1rem 0;
    }
    
    /* Hide Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Responsive */
    @media (max-width: 768px) {
        .header-title {
            font-size: 2rem;
        }
        .metric-value {
            font-size: 2rem;
        }
        .prediction-value {
            font-size: 3rem;
        }
    }
    </style>
""", unsafe_allow_html=True)

# Fonction pour charger le modèle
@st.cache_resource
def load_model():
    """Charge le modèle XGBoost et les transformateurs"""
    try:
        model = xgb.XGBClassifier()
        model.load_model('xgboost_patient_churn_optimized.json')
        
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        with open('encoders.pkl', 'rb') as f:
            encoders = pickle.load(f)
        
        return model, scaler, encoders
    except Exception as e:
        st.error(f"Erreur lors du chargement du modèle: {e}")
        return None, None, None

# Fonction pour prédire
def predict_churn(patient_data, model, scaler, encoders):
    """Prédit le churn pour un patient"""
    try:
        # Encoder les variables catégorielles
        patient_data['Gender'] = encoders['gender'].transform([patient_data['Gender']])[0]
        patient_data['State'] = encoders['state'].transform([patient_data['State']])[0]
        patient_data['Specialty'] = encoders['specialty'].transform([patient_data['Specialty']])[0]
        patient_data['Insurance_Type'] = encoders['insurance'].transform([patient_data['Insurance_Type']])[0]
        
        # Créer DataFrame
        X_new = pd.DataFrame([patient_data])
        
        # Standardiser
        X_new_scaled = scaler.transform(X_new)
        
        # Prédire
        churn_proba = model.predict_proba(X_new_scaled)[0][1]
        churn_pred = model.predict(X_new_scaled)[0]
        
        return churn_proba, churn_pred
    except Exception as e:
        st.error(f"Erreur lors de la prédiction: {e}")
        return None, None

# Header
st.markdown("""
    <div class="header-container">
        <h1 class="header-title"> Patient Churn Prediction</h1>
        <p class="header-subtitle">Système Intelligent de Prédiction du Risque de Départ des Patients</p>
    </div>
""", unsafe_allow_html=True)

# Charger le modèle
model, scaler, encoders = load_model()

# Sidebar
with st.sidebar:
    st.markdown("### 🎯 Navigation")
    page = st.radio(
        "",
        [" Accueil", " Prédiction", " Dashboard", " Analytics"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.markdown("### 📌 Informations")
    st.markdown("""
        <div style='background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 10px; color: white;'>
            <b>Modèle:</b> XGBoost<br>
            <b>Accuracy:</b> 72%<br>
            <b>ROC AUC:</b> 0.68<br>
            <b>Features:</b> 18<br>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 🎨 Thème")
    theme = st.selectbox("", ["Violet", "Bleu", "Vert"], label_visibility="collapsed")

# 🎨 Thèmes dynamiques 
if theme == "Violet": 
    st.markdown(""" <style> .header-container {background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);} 
                [data-testid="stSidebar"] {background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);} 
                .metric-value {color: #667eea;} 
                .feature-rank {background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);}
                </style> 
        """, unsafe_allow_html=True) 
elif theme == "Bleu": 
    st.markdown(""" <style> .header-container {background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);} 
                [data-testid="stSidebar"] {background: linear-gradient(180deg, #1e3c72 0%, #2a5298 100%);} 
                .metric-value {color: #2a5298;} 
                .feature-rank {background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);}
                 </style> 
        """, unsafe_allow_html=True)
elif theme == "Vert": 
    st.markdown(""" <style> .header-container {background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);} 
                [data-testid="stSidebar"] {background: linear-gradient(180deg, #11998e 0%, #38ef7d 100%);} .metric-value {color: #11998e;} .feature-rank {background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);} </style> """, unsafe_allow_html=True)

# Page d'accueil
if page == " Accueil":
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
            <div class="metric-card">
                <p class="metric-title">Total Patients</p>
                <h2 class="metric-value">2,000</h2>
                <p class="metric-delta">↑ 15% vs mois dernier</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="metric-card">
                <p class="metric-title">Taux de Churn</p>
                <h2 class="metric-value">68.4%</h2>
                <p class="metric-delta" style="color: #f56565;">↑ 3.2% vs mois dernier</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
            <div class="metric-card">
                <p class="metric-title">Patients à Risque</p>
                <h2 class="metric-value">1,367</h2>
                <p class="metric-delta">Nécessite attention</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("###  Pourquoi Prédire le Churn ?")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
            <div class="info-box">
                <h3 class="info-box-title"> Impact Financier</h3>
                <p class="info-box-text">
                    La perte d'un patient coûte en moyenne <b>$5,000 en valeur vie</b>. 
                    Réduire le churn de 10% peut sauvegarder <b>$685,000</b> de revenus annuels.
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="info-box">
                <h3 class="info-box-title"> Intervention Proactive</h3>
                <p class="info-box-text"
                    Identifier les patients à risque permet d'intervenir <b>avant</b> qu'ils ne partent,
                    avec des actions ciblées et personnalisées.
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="info-box">
                <h3 class="info-box-title">Décisions Basées sur les Données</h3>
                <p class="info-box-text">
                    Notre modèle XGBoost analyse <b>18 facteurs</b> pour identifier les patients
                    à haut risque avec une précision de <b>72%</b>.
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="info-box">
                <h3 class="info-box-title"> Optimisation des Ressources</h3>
                <p class="info-box-text">
                    Concentrez vos efforts sur les <b>patients qui en ont le plus besoin</b>,
                    maximisant ainsi le ROI de vos actions de rétention.
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("###  Top 5 Facteurs de Churn")
    
    features_data = [
        {"rank": 1, "name": "Overall Satisfaction", "value": "12.8%"},
        {"rank": 2, "name": "Tenure Months", "value": "10.8%"},
        {"rank": 3, "name": "Days Since Last Visit", "value": "10.2%"},
        {"rank": 4, "name": "Distance To Facility", "value": "10.1%"},
        {"rank": 5, "name": "Out Of Pocket Cost", "value": "8.0%"}
    ]
    
    for feature in features_data:
        st.markdown(f"""
            <div class="feature-card">
                <div class="feature-rank">{feature['rank']}</div>
                <div class="feature-name">{feature['name']}</div>
                <div class="feature-value">{feature['value']}</div>
            </div>
        """, unsafe_allow_html=True)

# Page de prédiction
elif page == " Prédiction":
    st.markdown("###  Prédire le Risque de Churn d'un Patient")
    
    if model is None:
        st.error(" Le modèle n'a pas pu être chargé. Assurez-vous que les fichiers du modèle sont présents.")
    else:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("####  Informations Démographiques")
            age = st.number_input("Âge", min_value=18, max_value=100, value=45)
            gender = st.selectbox("Genre", ["Male", "Female"])
            state = st.selectbox("État", ["CA", "FL", "MI", "OH", "NC", "PA","IL", "NY", "GA", "TX", ""])
            
            st.markdown("####  Informations Médicales")
            specialty = st.selectbox("Spécialité", ["Cardiology", "Orthopedics", "Pediatrics", "Dermatology", "General Practice"])
            insurance_type = st.selectbox("Type d'Assurance", ["Private", "Medicare", "Medicaid"])
            tenure_months = st.number_input("Durée de Relation (mois)", min_value=1, max_value=120, value=24)
            
            st.markdown("####  Activité")
            visits_last_year = st.number_input("Visites l'Année Dernière", min_value=0, max_value=50, value=3)
            missed_appointments = st.number_input("Rendez-vous Manqués", min_value=0, max_value=20, value=1)
            days_since_last_visit = st.number_input("Jours Depuis Dernière Visite", min_value=0, max_value=365, value=90)
        
        with col2:
            st.markdown("####  Satisfaction")
            overall_satisfaction = st.slider("Satisfaction Globale", 1.0, 5.0, 3.5, 0.1)
            wait_time_satisfaction = st.slider("Satisfaction Temps d'Attente", 1.0, 5.0, 4.0, 0.1)
            staff_satisfaction = st.slider("Satisfaction Personnel", 1.0, 5.0, 4.2, 0.1)
            provider_rating = st.slider("Évaluation Médecin", 1.0, 5.0, 4.5, 0.1)
            
            st.markdown("####  Aspects Financiers")
            avg_out_of_pocket_cost = st.number_input("Coût Moyen à Charge ($)", min_value=0, max_value=1000, value=150)
            billing_issues = st.number_input("Problèmes de Facturation", min_value=0, max_value=10, value=0)
            
            st.markdown("####  Engagement")
            portal_usage = st.number_input("Utilisation Portail Patient", min_value=0, max_value=100, value=5)
            referrals_made = st.number_input("Recommandations Faites", min_value=0, max_value=20, value=1)
            distance_to_facility = st.number_input("Distance à l'Établissement (miles)", min_value=0.5, max_value=50.0, value=12.5, step=0.5)
        
        if st.button(" Prédire le Risque de Churn", use_container_width=True):
            # Créer le dictionnaire de données
            patient_data = {
                'Age': age,
                'Gender': gender,
                'State': state,
                'Tenure_Months': tenure_months,
                'Specialty': specialty,
                'Insurance_Type': insurance_type,
                'Visits_Last_Year': visits_last_year,
                'Missed_Appointments': missed_appointments,
                'Days_Since_Last_Visit': days_since_last_visit,
                'Overall_Satisfaction': overall_satisfaction,
                'Wait_Time_Satisfaction': wait_time_satisfaction,
                'Staff_Satisfaction': staff_satisfaction,
                'Provider_Rating': provider_rating,
                'Avg_Out_Of_Pocket_Cost': avg_out_of_pocket_cost,
                'Billing_Issues': billing_issues,
                'Portal_Usage': portal_usage,
                'Referrals_Made': referrals_made,
                'Distance_To_Facility_Miles': distance_to_facility
            }
            
            # Faire la prédiction
            churn_proba, churn_pred = predict_churn(patient_data, model, scaler, encoders)
            
            if churn_proba is not None:
                # Afficher le résultat
                risk_class = "prediction-high-risk" if churn_proba > 0.7 else "prediction-low-risk"
                risk_label = " RISQUE ÉLEVÉ" if churn_proba > 0.7 else "RISQUE FAIBLE"
                
                st.markdown(f"""
                    <div class="prediction-card {risk_class}">
                        <div class="prediction-title">Probabilité de Churn</div>
                        <div class="prediction-value">{churn_proba:.1%}</div>
                        <div class="prediction-label">{risk_label}</div>
                    </div>
                """, unsafe_allow_html=True)
                
                # Recommandations
                st.markdown("### Recommandations")
                
                if churn_proba > 0.7:
                    st.markdown("""
                        <div class="alert-danger">
                            <b> ACTION URGENTE REQUISE</b><br>
                            Ce patient présente un risque élevé de churn. Interventions recommandées :
                            <ul>
                                <li>Appel personnalisé du médecin traitant</li>
                                <li>Proposition de consultation gratuite</li>
                                <li>Enquête de satisfaction approfondie</li>
                                <li>Révision du plan de soins</li>
                            </ul>
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                        <div class="alert-success">
                            <b> PATIENT À FAIBLE RISQUE</b><br>
                            Ce patient semble satisfait. Actions préventives :
                            <ul>
                                <li>Maintenir la qualité de service</li>
                                <li>Suivi régulier de satisfaction</li>
                                <li>Programme de fidélité</li>
                            </ul>
                        </div>
                    """, unsafe_allow_html=True)
                
                # Facteurs contributifs
                st.markdown("###  Facteurs Contributifs")
                
                factors = []
                if overall_satisfaction < 3.5:
                    factors.append(("Satisfaction Globale Faible", overall_satisfaction, 5.0))
                if days_since_last_visit > 60:
                    factors.append(("Inactivité Prolongée", days_since_last_visit, 365))
                if distance_to_facility > 25:
                    factors.append(("Distance Élevée", distance_to_facility, 50))
                if avg_out_of_pocket_cost > 200:
                    factors.append(("Coûts Élevés", avg_out_of_pocket_cost, 1000))
                
                if factors:
                    for factor_name, value, max_val in factors:
                        progress = min(value / max_val, 1.0)
                        st.progress(progress, text=f"{factor_name}: {value:.1f}")
                else:
                    st.success(" Aucun facteur de risque majeur identifié")

# Page Dashboard
elif page == " Dashboard":
    st.markdown("###  Dashboard de Suivi du Churn")
    
    # Métriques principales
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
            <div class="metric-card">
                <p class="metric-title">Patients Totaux</p>
                <h2 class="metric-value">2,000</h2>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="metric-card">
                <p class="metric-title">Taux Churn</p>
                <h2 class="metric-value">68.4%</h2>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
            <div class="metric-card">
                <p class="metric-title">Risque Élevé</p>
                <h2 class="metric-value">820</h2>
            </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
            <div class="metric-card">
                <p class="metric-title">Risque Faible</p>
                <h2 class="metric-value">633</h2>
            </div>
        """, unsafe_allow_html=True)
    
    # Graphiques
    col1, col2 = st.columns(2)
    
    with col1:
        # Distribution du risque
        fig = go.Figure(data=[go.Pie(
            labels=['Risque Élevé (>70%)', 'Risque Moyen (40-70%)', 'Risque Faible (<40%)'],
            values=[820, 547, 633],
            marker=dict(colors=['#f56565', '#ed8936', '#48bb78']),
            hole=0.4
        )])
        fig.update_layout(
            title="Distribution du Risque de Churn",
            height=400,
            showlegend=True,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Évolution mensuelle
        months = ['Jan', 'Fév', 'Mar', 'Avr', 'Mai', 'Juin']
        churn_rate = [62, 65, 67, 66, 68, 68.4]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=months, y=churn_rate,
            mode='lines+markers',
            name='Taux de Churn',
            line=dict(color='#667eea', width=3),
            marker=dict(size=10)
        ))
        fig.update_layout(
            title="Évolution du Taux de Churn",
            xaxis_title="Mois",
            yaxis_title="Taux de Churn (%)",
            height=400,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Facteurs de churn
    st.markdown("### 🔍 Analyse des Facteurs de Churn")
    
    features = ['Overall Satisfaction', 'Tenure Months', 'Days Since Visit', 'Distance', 'Out Of Pocket Cost']
    importance = [12.8, 10.8, 10.2, 10.1, 8.0]
    
    fig = go.Figure(go.Bar(
        x=importance,
        y=features,
        orientation='h',
        marker=dict(
            color=importance,
            colorscale='Viridis',
            showscale=True
        )
    ))
    fig.update_layout(
        title="Importance des Features (Top 5)",
        xaxis_title="Importance (%)",
        height=400,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    st.plotly_chart(fig, use_container_width=True)

# Page Analytics
elif page == " Analytics":
    st.markdown("###  Analyses Avancées")
    
    tab1, tab2, tab3 = st.tabs([" Segmentation", " Interventions", " ROI"])
    
    with tab1:
        st.markdown("#### Segmentation des Patients par Risque")
        
        # Créer des données simulées
        segments_data = pd.DataFrame({
            'Segment': ['Risque Très Élevé', 'Risque Élevé', 'Risque Moyen', 'Risque Faible'],
            'Nombre': [420, 400, 547, 633],
            'Churn Réel (%)': [95, 85, 60, 25],
            'Action Recommandée': ['Urgente', 'Prioritaire', 'Préventive', 'Surveillance']
        })
        
        st.dataframe(segments_data, use_container_width=True, hide_index=True)
        
        # Graphique de segmentation
        fig = go.Figure(data=[
            go.Bar(name='Nombre de Patients', x=segments_data['Segment'], y=segments_data['Nombre'],
                   marker_color='#667eea'),
            go.Bar(name='Churn Réel (%)', x=segments_data['Segment'], y=segments_data['Churn Réel (%)'],
                   marker_color='#f56565')
        ])
        fig.update_layout(barmode='group', height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.markdown("#### Efficacité des Interventions")
        
        interventions_data = pd.DataFrame({
            'Intervention': ['Appel Personnalisé', 'Consultation Gratuite', 'Programme Fidélité', 'Réduction Coûts'],
            'Patients Ciblés': [250, 180, 400, 300],
            'Taux Rétention (%)': [45, 38, 28, 35],
            'Coût Unitaire ($)': [50, 200, 100, 150]
        })
        
        st.dataframe(interventions_data, use_container_width=True, hide_index=True)
        
        # ROI par intervention
        interventions_data['ROI'] = (interventions_data['Patients Ciblés'] * interventions_data['Taux Rétention (%)'] / 100 * 5000 - 
                                     interventions_data['Patients Ciblés'] * interventions_data['Coût Unitaire ($)']) / \
                                     (interventions_data['Patients Ciblés'] * interventions_data['Coût Unitaire ($)']) * 100
        
        fig = go.Figure(data=[
            go.Bar(x=interventions_data['Intervention'], y=interventions_data['ROI'],
                   marker_color=['#48bb78' if x > 100 else '#f56565' for x in interventions_data['ROI']])
        ])
        fig.update_layout(
            title="ROI par Type d'Intervention (%)",
            yaxis_title="ROI (%)",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.markdown("#### Calcul du ROI")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
                <div class="info-box">
                    <h3 class="info-box-title"> Scénario de Base</h3>
                    <p class="info-box-text">
                        <b>Patients à risque:</b> 1,367<br>
                        <b>Valeur vie patient:</b> $5,000<br>
                        <b>Perte potentielle:</b> $6,835,000
                    </p>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
                <div class="info-box">
                    <h3 class="info-box-title"> Avec Interventions</h3>
                    <p class="info-box-text">
                        <b>Réduction churn:</b> 10%<br>
                        <b>Patients retenus:</b> 137<br>
                        <b>Revenu sauvegardé:</b> $685,000
                    </p>
                </div>
            """, unsafe_allow_html=True)
        
        # Calculateur ROI interactif
        st.markdown("#### Calculateur ROI Personnalisé")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            reduction_target = st.slider("Réduction de Churn Ciblée (%)", 5, 30, 10)
        with col2:
            ltv = st.number_input("Valeur Vie Patient ($)", 1000, 10000, 5000, 500)
        with col3:
            intervention_cost = st.number_input("Coût Programme ($)", 10000, 200000, 50000, 5000)
        
        patients_retained = int(1367 * reduction_target / 100)
        revenue_saved = patients_retained * ltv
        roi = ((revenue_saved - intervention_cost) / intervention_cost) * 100
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f"""
                <div class="metric-card">
                    <p class="metric-title">Patients Retenus</p>
                    <h2 class="metric-value">{patients_retained}</h2>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                <div class="metric-card">
                    <p class="metric-title">Revenu Sauvegardé</p>
                    <h2 class="metric-value">${revenue_saved:,}</h2>
                </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
                <div class="metric-card">
                    <p class="metric-title">ROI</p>
                    <h2 class="metric-value">{roi:.0f}%</h2>
                </div>
            """, unsafe_allow_html=True)


# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #7<18096; font-size: 0.9rem;'>
        Développé par TCHATCIM Anne ROse.
    </div>
""", unsafe_allow_html=True)
