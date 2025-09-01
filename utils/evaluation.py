import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

class ModelEvaluator:
    """
    Class for evaluating model performance.
    """
    def __init__(self, y_true, y_pred, y_prob=None, class_names=None):
        """
        Initialize the ModelEvaluator with true and predicted values.
        
        Parameters:
        -----------
        y_true : array-like
            True labels.
        y_pred : array-like
            Predicted labels.
        y_prob : array-like, optional
            Predicted probabilities.
        class_names : list, optional
            List of class names.
        """
        self.y_true = y_true
        self.y_pred = y_pred
        self.y_prob = y_prob
        self.class_names = class_names
        
    def calculate_metrics(self):
        """
        Calculate evaluation metrics.
        
        Returns:
        --------
        dict
            Dictionary of evaluation metrics.
        """
        # Basic metrics
        accuracy = accuracy_score(self.y_true, self.y_pred)
        precision = precision_score(self.y_true, self.y_pred, average='weighted')
        recall = recall_score(self.y_true, self.y_pred, average='weighted')
        f1 = f1_score(self.y_true, self.y_pred, average='weighted')
        
        # Confusion matrix
        cm = confusion_matrix(self.y_true, self.y_pred)
        
        # Classification report
        report = classification_report(self.y_true, self.y_pred, output_dict=True)
        
        # Combine all metrics
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm,
            'classification_report': report
        }
        
        return metrics
    
    def plot_confusion_matrix(self, figsize=(10, 8), cmap='Blues'):
        """
        Plot the confusion matrix.
        
        Parameters:
        -----------
        figsize : tuple, default=(10, 8)
            Figure size.
        cmap : str, default='Blues'
            Colormap for the confusion matrix.
            
        Returns:
        --------
        matplotlib.figure.Figure
            Figure object.
        """
        # Calculate confusion matrix
        cm = confusion_matrix(self.y_true, self.y_pred)
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot heatmap
        im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
        ax.figure.colorbar(im, ax=ax)
        
        # Set labels
        if self.class_names is not None:
            tick_marks = np.arange(len(self.class_names))
            ax.set_xticks(tick_marks)
            ax.set_yticks(tick_marks)
            ax.set_xticklabels(self.class_names, rotation=45, ha='right')
            ax.set_yticklabels(self.class_names)
        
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
    
    def plot_roc_curve(self, figsize=(10, 8)):
        """
        Plot ROC curves for multi-class classification.
        
        Parameters:
        -----------
        figsize : tuple, default=(10, 8)
            Figure size.
            
        Returns:
        --------
        matplotlib.figure.Figure
            Figure object.
        """
        # Check if probabilities are available
        if self.y_prob is None:
            return None
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Get number of classes
        n_classes = self.y_prob.shape[1]
        
        # Compute ROC curve and ROC area for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        # Convert y_true to one-hot encoding
        y_true_bin = np.zeros((len(self.y_true), n_classes))
        for i in range(len(self.y_true)):
            y_true_bin[i, self.y_true[i]] = 1
        
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], self.y_prob[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Compute micro-average ROC curve and ROC area
        fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), self.y_prob.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        
        # Plot ROC curves
        ax.plot(fpr["micro"], tpr["micro"],
                label=f'micro-average ROC curve (area = {roc_auc["micro"]:.2f})',
                color='deeppink', linestyle=':', linewidth=4)
        
        # Plot individual class ROC curves
        if self.class_names is not None and len(self.class_names) <= 10:  # Limit to 10 classes for visibility
            for i, class_name in enumerate(self.class_names[:10]):
                ax.plot(fpr[i], tpr[i], 
                        label=f'ROC curve of {class_name} (area = {roc_auc[i]:.2f})')
        
        # Set labels and title
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('Receiver Operating Characteristic (ROC) Curve')
        ax.legend(loc="lower right")
        ax.plot([0, 1], [0, 1], 'k--')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        
        fig.tight_layout()
        return fig
    
    def get_classification_report(self):
        """
        Get the classification report as a DataFrame.
        
        Returns:
        --------
        pandas.DataFrame
            Classification report as a DataFrame.
        """
        report = classification_report(self.y_true, self.y_pred, output_dict=True)
        
        # Convert to DataFrame
        df_report = pd.DataFrame(report).transpose()
        
        return df_report
