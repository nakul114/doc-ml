import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

def plot_training_history(history):
    """
    Plot the training history for the model
    
    Args:
        history: Training history dictionary
    
    Returns:
        fig: Matplotlib figure object
    """
    # Ensure history is a dictionary
    if history is None or not isinstance(history, dict):
        # Create a default figure with a message
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No training history available", 
                horizontalalignment='center', verticalalignment='center',
                transform=ax.transAxes, fontsize=14)
        ax.set_axis_off()
        return fig
    
    # Set up the figure
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Check if we have accuracy metrics
    has_accuracy = 'accuracy' in history
    has_val_accuracy = 'val_accuracy' in history and history['val_accuracy'] is not None
    
    # Check if we have loss metrics
    has_loss = 'loss' in history 
    has_val_loss = 'val_loss' in history and history['val_loss'] is not None
    
    # Plot accuracy if available
    if has_accuracy:
        axes[0].plot(history['accuracy'], label='Training Accuracy')
        if has_val_accuracy:
            axes[0].plot(history['val_accuracy'], label='Validation Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
    else:
        axes[0].text(0.5, 0.5, "No accuracy data available", 
                horizontalalignment='center', verticalalignment='center',
                transform=axes[0].transAxes)
        axes[0].set_axis_off()
    
    # Plot loss if available
    if has_loss:
        axes[1].plot(history['loss'], label='Training Loss')
        if has_val_loss:
            axes[1].plot(history['val_loss'], label='Validation Loss')
        axes[1].set_title('Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
    else:
        axes[1].text(0.5, 0.5, "No loss data available", 
                horizontalalignment='center', verticalalignment='center',
                transform=axes[1].transAxes)
        axes[1].set_axis_off()
    
    plt.tight_layout()
    return fig

def plot_confusion_matrix(y_true, y_pred, class_names=None):
    """
    Plot confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Names of classes
    
    Returns:
        fig: Matplotlib figure object
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    
    if class_names is not None:
        tick_marks = np.arange(len(class_names))
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        ax.set_yticklabels(class_names)
    
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Confusion Matrix')
    
    plt.tight_layout()
    return fig

def get_disease_symptom_distribution(data):
    """
    Get the distribution of symptoms per disease
    
    Args:
        data: Cleaned DataFrame with disease and symptom data
    
    Returns:
        fig: Matplotlib figure object
    """
    # Get the count of symptoms per disease
    disease_symptom_counts = {}
    for _, row in data.iterrows():
        disease = row['Disease']
        symptoms = row['All_Symptoms']
        
        if isinstance(symptoms, list):
            num_symptoms = len([s for s in symptoms if isinstance(s, str) and s.strip()])
        else:
            num_symptoms = 0
        
        if disease in disease_symptom_counts:
            disease_symptom_counts[disease].append(num_symptoms)
        else:
            disease_symptom_counts[disease] = [num_symptoms]
    
    # Calculate average symptoms per disease
    disease_avg_symptoms = {disease: np.mean(counts) for disease, counts in disease_symptom_counts.items()}
    
    # Create DataFrame for plotting
    df_plot = pd.DataFrame({
        'Disease': list(disease_avg_symptoms.keys()),
        'Average Symptoms': list(disease_avg_symptoms.values())
    })
    
    # Sort by average symptoms
    df_plot = df_plot.sort_values('Average Symptoms', ascending=False)
    
    # Plot
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.barplot(x='Average Symptoms', y='Disease', data=df_plot.head(15), palette='viridis', ax=ax)
    ax.set_title('Average Number of Symptoms per Disease (Top 15)')
    ax.set_xlabel('Average Number of Symptoms')
    ax.set_ylabel('Disease')
    
    plt.tight_layout()
    return fig

def get_medication_frequency(data):
    """
    Calculate the frequency of medications
    
    Args:
        data: Cleaned DataFrame with medication data
    
    Returns:
        fig: Matplotlib figure object
    """
    # Extract all medications
    all_medications = []
    for medications in data['Medication']:
        if isinstance(medications, list):
            all_medications.extend(medications)
    
    # Count frequency
    medication_counts = pd.Series(all_medications).value_counts().reset_index()
    medication_counts.columns = ['Medication', 'Count']
    
    # Plot
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.barplot(x='Count', y='Medication', data=medication_counts.head(15), palette='viridis', ax=ax)
    ax.set_title('Frequency of Medications (Top 15)')
    ax.set_xlabel('Count')
    ax.set_ylabel('Medication')
    
    plt.tight_layout()
    return fig

def get_medication_recommendations(predictions, confidence_scores, label_encoder, clean_data, top_n=3):
    """
    Get medication recommendations based on model predictions
    
    Args:
        predictions: Array of predicted disease indices
        confidence_scores: Array of confidence scores for predictions
        label_encoder: LabelEncoder used to encode disease labels
        clean_data: Cleaned DataFrame with disease and medication data
        top_n: Number of top recommendations to return
    
    Returns:
        list: List of dictionaries with recommendations
    """
    # Get predicted disease names
    predicted_diseases = label_encoder.inverse_transform(predictions)
    
    # Get medication recommendations for each disease
    recommendations = []
    
    for i, disease in enumerate(predicted_diseases):
        # Get medications for this disease
        disease_data = clean_data[clean_data['Disease'] == disease]
        
        if len(disease_data) > 0:
            # Get medications
            medications = disease_data['Medication'].iloc[0]
            
            # Get precautions
            precautions = []
            for j in range(1, 5):
                col = f'Precaution_{j}'
                if col in disease_data.columns:
                    precaution = disease_data[col].iloc[0]
                    if precaution and not pd.isna(precaution) and str(precaution).strip():
                        precautions.append(precaution)
            
            # Add to recommendations
            recommendations.append({
                'disease': disease,
                'confidence': confidence_scores[i],
                'medications': medications,
                'precautions': precautions
            })
    
    # Sort by confidence score and get top N
    recommendations = sorted(recommendations, key=lambda x: x['confidence'], reverse=True)[:top_n]
    
    return recommendations