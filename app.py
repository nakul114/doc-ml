import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from data_preprocessing import preprocess_pipeline, process_user_input, get_all_symptoms
from models.synthetic_lstm import load_or_train_hybrid_model
from utils import plot_training_history, plot_confusion_matrix, get_disease_symptom_distribution, get_medication_frequency, get_medication_recommendations
import database as db

# Set page config
st.set_page_config(
    page_title="Medication Recommendation System",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize database if it doesn't exist
if not os.path.exists(db.DB_PATH):
    with st.spinner("Initializing database..."):
        db.init_db()
        st.success("Database initialized successfully!")

# Initialize session state for user
if 'user_id' not in st.session_state:
    st.session_state.user_id = None
if 'user_name' not in st.session_state:
    st.session_state.user_name = None

# Cache data loading to improve performance
@st.cache_data
def load_data():
    try:
        data_path = "attached_assets/merged_health_dataset.csv"
        data = pd.read_csv(data_path)
        return data
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

# Cache model loading to improve performance
@st.cache_resource
def load_model():
    try:
        # Preprocess data
        data_path = "attached_assets/merged_health_dataset.csv"
        X_train_hybrid, X_test_hybrid, y_train, y_test, feature_metadata, clean_data, X_train, X_test = preprocess_pipeline(data_path)
        
        if X_train_hybrid is None:
            return None, None, None
        
        # Get number of classes
        num_classes = len(feature_metadata['label_encoder'].classes_)
        
        # Load or train hybrid LSTM-GB model
        model = load_or_train_hybrid_model(X_train_hybrid, X_test_hybrid, y_train, y_test, num_classes)
        
        return model, feature_metadata, clean_data
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None

# Title and intro
st.title("💊 Personalized Medication Recommendation System")
st.markdown("""
This application uses a hybrid deep learning model combining LSTM (Long Short-Term Memory) neural networks and Gradient Boosting
to recommend medications based on symptoms. Enter your symptoms to get personalized medication recommendations.
""")

# Quick login/profile section at the top
user_col1, user_col2 = st.columns([3, 1])
with user_col2:
    if st.session_state.user_id:
        st.info(f"Logged in as: {st.session_state.user_name}")
        if st.button("Logout"):
            st.session_state.user_id = None
            st.session_state.user_name = None
            st.rerun()
    else:
        st.warning("Not logged in")
        if st.button("Login/Create Profile"):
            st.switch_page("pages/user_profile.py")

# Load data and model
with user_col1:
    with st.spinner("Loading data and model..."):
        data = load_data()
        model, feature_metadata, clean_data = load_model()

if data is None:
    st.error("Failed to load dataset. Please check the file path and try again.")
    st.stop()

if model is None or feature_metadata is None:
    st.error("Failed to load or train model. Please check the logs and try again.")
    st.stop()

# Sidebar with model info
with st.sidebar:
    st.header("About the Model")
    st.markdown("""
    ### Hybrid Deep Learning Model
    This system uses a hybrid approach combining:
    
    - **LSTM (Long Short-Term Memory)**: Deep learning model that captures sequential symptom relationships
    - **Gradient Boosting (XGBoost)**: Enhances classification accuracy with decision trees
    
    The combination provides more accurate medication recommendations by leveraging the strengths of both deep learning and gradient boosting.
    """)
    
    st.header("Dataset Information")
    st.write(f"Total diseases: {data['Disease'].nunique()}")
    st.write(f"Total unique symptoms: {len(feature_metadata['feature_names'])}")
    st.write(f"Total records: {len(data)}")
    
    # Display a few example diseases
    st.header("Sample Diseases")
    st.write(", ".join(data['Disease'].sample(5).tolist()))
    
    # Add links to other pages
    st.sidebar.markdown("---")
    st.sidebar.header("Navigation")
    st.sidebar.markdown("""
    - [User Profile](/user_profile)
    - [Database Admin](/database_admin)
    """)

# Main interface - Tabs
tab1, tab2, tab3 = st.tabs(["Medication Recommendation", "Model Performance", "Dataset Exploration"])

with tab1:
    st.header("Get Medication Recommendations")
    
    # Get list of all symptoms
    all_symptoms = get_all_symptoms(feature_metadata)
    
    # Select symptoms
    selected_symptoms = st.multiselect(
        "Select your symptoms",
        options=all_symptoms,
        help="Select all symptoms you're experiencing"
    )
    
    # Severity for each selected symptom
    symptom_severity = {}
    if selected_symptoms:
        st.write("Rate the severity of each symptom (1: Mild, 5: Severe)")
        cols = st.columns(3)
        for i, symptom in enumerate(selected_symptoms):
            col_idx = i % 3
            with cols[col_idx]:
                severity = st.slider(
                    f"{symptom}",
                    min_value=1,
                    max_value=5,
                    value=3,
                    key=f"severity_{i}"
                )
                symptom_severity[symptom] = severity
    
    # Prediction button
    if st.button("Get Medication Recommendations", type="primary") and selected_symptoms:
        with st.spinner("Analyzing symptoms..."):
            try:
                # Prepare input for prediction
                symptom_dict = {symptom: severity for symptom, severity in symptom_severity.items()}
                input_features = process_user_input(symptom_dict, feature_metadata)
                
                # Get predictions
                predictions, confidence_scores = model.predict(input_features)
                
                # Get medication recommendations
                recommendations = get_medication_recommendations(
                    predictions, 
                    confidence_scores, 
                    feature_metadata['label_encoder'], 
                    clean_data
                )
                
                # Save to database if user is logged in
                if st.session_state.user_id:
                    # Save health record
                    health_record_id = db.add_health_record(st.session_state.user_id, symptom_dict)
                    
                    # Save recommendations
                    for rec in recommendations:
                        db.add_recommendation(
                            health_record_id,
                            rec['disease'],
                            float(rec['confidence']),
                            rec['medications'] if isinstance(rec['medications'], list) else [],
                            rec['precautions'] if isinstance(rec['precautions'], list) else []
                        )
                    
                    st.success("Consultation saved to your profile!")
                else:
                    # Prompt to create account
                    st.warning("Create a profile to save your consultation history!")
                    if st.button("Create Profile"):
                        st.switch_page("pages/user_profile.py")
                
                # Display results
                st.subheader("Analysis Results")
                
                for i, rec in enumerate(recommendations):
                    with st.expander(f"Recommendation {i+1}: {rec['disease']} (Confidence: {rec['confidence']:.2f})", expanded=(i==0)):
                        st.write("### Recommended Medications:")
                        
                        if isinstance(rec['medications'], list):
                            for j, med in enumerate(rec['medications']):
                                st.write(f"{j+1}. {med}")
                        else:
                            st.write("Medication information not available")
                        
                        # Get precautions
                        if rec['precautions']:
                            st.write("### Precautions:")
                            for precaution in rec['precautions']:
                                st.write(f"- {precaution}")
                
                # Important disclaimer
                st.info("**Disclaimer**: This is an AI-powered recommendation system and should not replace professional medical advice. Please consult a healthcare professional before taking any medication.")
            
            except Exception as e:
                st.error(f"Error generating recommendations: {e}")
    
    elif not selected_symptoms and st.session_state.get('_button_clicked', False):
        st.warning("Please select at least one symptom to get recommendations.")

with tab2:
    st.header("Model Performance")
    
    # Model evaluation metrics
    st.subheader("Performance Metrics")
    
    # Get evaluation metrics if available
    if hasattr(model, 'evaluation_metrics') and model.evaluation_metrics:
        metrics = model.evaluation_metrics
        
        # Create metrics display
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{metrics.get('accuracy', 0):.2f}")
        col2.metric("Precision", f"{metrics.get('precision', 0):.2f}")
        col3.metric("Recall", f"{metrics.get('recall', 0):.2f}")
        col4.metric("F1 Score", f"{metrics.get('f1', 0):.2f}")
        
        # Display confusion matrix if available
        if hasattr(model, 'confusion_matrix') and model.confusion_matrix is not None:
            st.subheader("Confusion Matrix")
            try:
                if len(model.confusion_matrix) > 50:  # If too many classes, show a subset
                    st.warning("Large confusion matrix (showing top 20 classes)")
                    fig, ax = plt.subplots(figsize=(10, 8))
                    sns.heatmap(model.confusion_matrix[:20, :20], annot=False, cmap='Blues', ax=ax)
                    ax.set_xlabel('Predicted')
                    ax.set_ylabel('Actual')
                    st.pyplot(fig)
                else:
                    # Use simpler direct approach for plotting
                    fig, ax = plt.subplots(figsize=(10, 8))
                    sns.heatmap(model.confusion_matrix, annot=(len(model.confusion_matrix) < 20), 
                                cmap='Blues', fmt='.0f', ax=ax)
                    ax.set_xlabel('Predicted')
                    ax.set_ylabel('Actual')
                    ax.set_title('Confusion Matrix')
                    st.pyplot(fig)
            except Exception as e:
                st.error(f"Error plotting confusion matrix: {e}")
        
        # Display feature importance if available
        if hasattr(model, 'feature_importance') and model.feature_importance is not None:
            st.subheader("Feature Importance")
            
            try:
                # Get feature importance safely
                all_features = feature_metadata['feature_names']
                feature_imp = model.feature_importance
                
                # Determine the valid range for indices
                max_index = min(len(feature_imp), len(all_features))
                
                # Get valid indices for features sorted by importance
                sorted_indices = np.argsort(feature_imp)[::-1]
                valid_indices = [i for i in sorted_indices if i < max_index][:min(20, max_index)]
                
                if len(valid_indices) > 0:
                    # Extract features and importance values
                    top_features = [all_features[i] for i in valid_indices]
                    top_importance = [feature_imp[i] for i in valid_indices]
                    
                    # Create plot
                    fig, ax = plt.subplots(figsize=(10, 8))
                    sns.barplot(x=top_importance, y=top_features, palette="viridis", ax=ax)
                    ax.set_title('Top Symptom Importance')
                    ax.set_xlabel('Importance')
                    ax.set_ylabel('Symptom')
                    st.pyplot(fig)
                else:
                    st.info("Not enough feature importance data available for plotting.")
            except Exception as e:
                st.error(f"Error plotting feature importance: {e}")
    else:
        st.info("Model performance metrics will be available after training.")
    
    # Training history visualization
    if hasattr(model, 'history') and model.history:
        st.subheader("Training History")
        st.pyplot(plot_training_history(model.history))
    else:
        st.info("Training history will be available after training.")

with tab3:
    st.header("Dataset Exploration")
    
    # Display data samples
    st.subheader("Data Sample")
    st.dataframe(data.head(10))
    
    # Disease distribution
    st.subheader("Disease Distribution")
    disease_counts = data['Disease'].value_counts().reset_index()
    disease_counts.columns = ['Disease', 'Count']
    
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=disease_counts.head(15), x='Count', y='Disease', palette='viridis', ax=ax)
    ax.set_title('Top 15 Diseases in Dataset')
    st.pyplot(fig)
    
    # Disease-symptom distribution - with error handling
    st.subheader("Symptoms per Disease")
    try:
        st.pyplot(get_disease_symptom_distribution(clean_data))
    except Exception as e:
        st.error(f"Error displaying disease-symptom distribution: {e}")
    
    # Medication frequency - with error handling
    st.subheader("Most Common Medications")
    try:
        st.pyplot(get_medication_frequency(clean_data))
    except Exception as e:
        st.error(f"Error displaying medication frequency: {e}")
    
    # Common symptoms - with error handling
    st.subheader("Most Common Symptoms")
    
    try:
        # Extracting all symptoms from the dataset
        all_symptoms_flat = []
        
        if data is not None and 'All_Symptoms' in data.columns:
            for symptoms_list in data['All_Symptoms']:
                if isinstance(symptoms_list, str):
                    # Convert string representation to list
                    try:
                        symptom_list = eval(symptoms_list)
                        if isinstance(symptom_list, list):
                            all_symptoms_flat.extend([s.strip() for s in symptom_list if isinstance(s, str) and not pd.isna(s)])
                    except:
                        pass
                elif isinstance(symptoms_list, list):
                    # Already a list
                    all_symptoms_flat.extend([s.strip() for s in symptoms_list if isinstance(s, str) and not pd.isna(s)])
        
        if len(all_symptoms_flat) > 0:
            # Count occurrences of each symptom
            symptom_counts = pd.Series(all_symptoms_flat).value_counts().reset_index()
            symptom_counts.columns = ['Symptom', 'Count']
            
            # Plot top symptoms
            fig, ax = plt.subplots(figsize=(12, 6))
            top_symptoms = symptom_counts.head(15)
            if len(top_symptoms) > 0:
                sns.barplot(data=top_symptoms, x='Count', y='Symptom', palette='viridis', ax=ax)
                ax.set_title('Top 15 Most Common Symptoms')
                st.pyplot(fig)
            else:
                st.info("Not enough symptoms data to display chart")
        else:
            st.info("No symptoms data available for analysis")
    except Exception as e:
        st.error(f"Error processing symptoms data: {e}")

# Footer
st.markdown("---")
st.markdown("Developed with ❤️ using Streamlit, Sequential Deep Learning, and Gradient Boosting")