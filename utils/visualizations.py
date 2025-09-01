import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def plot_model_performance(history):
    """
    Plot model accuracy and loss during training.
    
    Parameters:
    -----------
    history : dict
        Training history from a Keras model.
        
    Returns:
    --------
    matplotlib.figure.Figure
        Figure object.
    """
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot accuracy
    if 'accuracy' in history and 'val_accuracy' in history:
        axes[0].plot(history['accuracy'], label='Training Accuracy')
        axes[0].plot(history['val_accuracy'], label='Validation Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
    
    # Plot loss
    if 'loss' in history and 'val_loss' in history:
        axes[1].plot(history['loss'], label='Training Loss')
        axes[1].plot(history['val_loss'], label='Validation Loss')
        axes[1].set_title('Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
    
    fig.tight_layout()
    return fig

def plot_symptom_importance(feature_importance, feature_names, top_n=20):
    """
    Plot feature importance for symptoms.
    
    Parameters:
    -----------
    feature_importance : numpy.ndarray
        Array of feature importance values.
    feature_names : list
        List of feature names.
    top_n : int, default=20
        Number of top features to display.
        
    Returns:
    --------
    matplotlib.figure.Figure
        Figure object.
    """
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Sort features by importance
    indices = np.argsort(feature_importance)[::-1]
    
    # Get top N features
    top_indices = indices[:min(top_n, len(feature_names))]
    top_importance = feature_importance[top_indices]
    top_names = [feature_names[i] for i in top_indices]
    
    # Create DataFrame for plotting
    df = pd.DataFrame({
        'Feature': top_names,
        'Importance': top_importance
    })
    
    # Plot feature importance
    sns.barplot(data=df, x='Importance', y='Feature', palette='viridis', ax=ax)
    
    # Set title and labels
    ax.set_title('Top Symptom Importance')
    ax.set_xlabel('Importance')
    ax.set_ylabel('Symptom')
    
    fig.tight_layout()
    return fig

def plot_disease_distribution(data, column='Disease', top_n=15):
    """
    Plot the distribution of diseases in the dataset.
    
    Parameters:
    -----------
    data : pandas.DataFrame
        The health dataset.
    column : str, default='Disease'
        The column containing disease names.
    top_n : int, default=15
        Number of top diseases to display.
        
    Returns:
    --------
    matplotlib.figure.Figure
        Figure object.
    """
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Count diseases
    disease_counts = data[column].value_counts().reset_index()
    disease_counts.columns = [column, 'Count']
    
    # Get top N diseases
    top_diseases = disease_counts.head(top_n)
    
    # Plot distribution
    sns.barplot(data=top_diseases, x='Count', y=column, palette='viridis', ax=ax)
    
    # Set title and labels
    ax.set_title(f'Top {top_n} Diseases')
    ax.set_xlabel('Count')
    ax.set_ylabel('Disease')
    
    fig.tight_layout()
    return fig

def plot_symptom_distribution(data, symptom_column='All_Symptoms', top_n=15):
    """
    Plot the distribution of symptoms in the dataset.
    
    Parameters:
    -----------
    data : pandas.DataFrame
        The health dataset.
    symptom_column : str, default='All_Symptoms'
        The column containing symptom lists.
    top_n : int, default=15
        Number of top symptoms to display.
        
    Returns:
    --------
    matplotlib.figure.Figure
        Figure object.
    """
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Extract all symptoms
    all_symptoms = []
    for symptoms_list in data[symptom_column]:
        if isinstance(symptoms_list, str):
            # Convert string representation to list
            try:
                symptom_list = eval(symptoms_list)
                all_symptoms.extend([s.strip() for s in symptom_list if isinstance(s, str) and not pd.isna(s)])
            except:
                continue
        elif isinstance(symptoms_list, list):
            all_symptoms.extend([s.strip() for s in symptoms_list if isinstance(s, str) and not pd.isna(s)])
    
    # Count symptoms
    symptom_counts = pd.Series(all_symptoms).value_counts().reset_index()
    symptom_counts.columns = ['Symptom', 'Count']
    
    # Get top N symptoms
    top_symptoms = symptom_counts.head(top_n)
    
    # Plot distribution
    sns.barplot(data=top_symptoms, x='Count', y='Symptom', palette='viridis', ax=ax)
    
    # Set title and labels
    ax.set_title(f'Top {top_n} Symptoms')
    ax.set_xlabel('Count')
    ax.set_ylabel('Symptom')
    
    fig.tight_layout()
    return fig

def plot_confusion_matrix(cm, class_names=None, figsize=(10, 8), cmap='Blues'):
    """
    Plot confusion matrix.
    
    Parameters:
    -----------
    cm : numpy.ndarray
        Confusion matrix.
    class_names : list, optional
        List of class names.
    figsize : tuple, default=(10, 8)
        Figure size.
    cmap : str, default='Blues'
        Colormap for the confusion matrix.
        
    Returns:
    --------
    matplotlib.figure.Figure
        Figure object.
    """
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot heatmap
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax)
    
    # Set labels
    if class_names is not None:
        tick_marks = np.arange(len(class_names))
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        ax.set_yticklabels(class_names)
    
    # Set title and labels
    ax.set_title('Confusion Matrix')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    
    # Add text annotations
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    fig.tight_layout()
    return fig
