import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, concatenate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import xgboost as xgb
import pickle
import os

from models.lstm_model import LSTMModel
from models.gradient_boosting_model import GradientBoostingModel

class HybridModel:
    """
    Hybrid model combining LSTM and Gradient Boosting for medication recommendation.
    """
    def __init__(self, num_features, num_classes, sequence_length=10, lstm_units=64, dropout_rate=0.3):
        """
        Initialize the hybrid model.
        
        Parameters:
        -----------
        num_features : int
            Number of features (symptoms).
        num_classes : int
            Number of classes (diseases).
        sequence_length : int, default=10
            Length of the symptom sequence.
        lstm_units : int, default=64
            Number of LSTM units.
        dropout_rate : float, default=0.3
            Dropout rate for regularization.
        """
        self.num_features = num_features
        self.num_classes = num_classes
        self.sequence_length = sequence_length
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        
        # Initialize component models
        self.lstm_model = LSTMModel(
            num_features=num_features, 
            num_classes=num_classes, 
            sequence_length=sequence_length,
            lstm_units=lstm_units,
            dropout_rate=dropout_rate
        )
        
        self.gb_model = GradientBoostingModel(
            num_features=num_features,
            num_classes=num_classes
        )
        
        # Placeholder for model metrics
        self.evaluation_metrics = None
        self.confusion_matrix = None
        self.feature_importance = None
        self.history = None
        
    def train(self, X_train, y_train, X_test, y_test, lstm_epochs=20, lstm_batch_size=32):
        """
        Train the hybrid model.
        
        Parameters:
        -----------
        X_train : tuple
            Tuple containing (sequence_features, flat_features) for training.
        y_train : numpy.ndarray
            Target labels for training.
        X_test : tuple
            Tuple containing (sequence_features, flat_features) for testing.
        y_test : numpy.ndarray
            Target labels for testing.
        lstm_epochs : int, default=20
            Number of epochs for LSTM training.
        lstm_batch_size : int, default=32
            Batch size for LSTM training.
            
        Returns:
        --------
        self
            Trained model instance.
        """
        # Unpack features
        X_seq_train, X_flat_train = X_train
        X_seq_test, X_flat_test = X_test
        
        # Train LSTM model
        print("Training LSTM model...")
        lstm_history = self.lstm_model.train(
            X_seq_train, y_train, X_seq_test, y_test, 
            epochs=lstm_epochs, batch_size=lstm_batch_size
        )
        
        # Get LSTM predictions
        lstm_probs_train = self.lstm_model.predict_proba(X_seq_train)
        lstm_probs_test = self.lstm_model.predict_proba(X_seq_test)
        
        # Combine LSTM probabilities with flat features for Gradient Boosting
        X_gb_train = np.hstack([X_flat_train, lstm_probs_train])
        X_gb_test = np.hstack([X_flat_test, lstm_probs_test])
        
        # Train Gradient Boosting model
        print("Training Gradient Boosting model...")
        self.gb_model.train(X_gb_train, y_train)
        
        # Get final predictions
        y_pred = self.predict_labels(X_test)
        
        # Calculate evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        cm = confusion_matrix(y_test, y_pred)
        
        self.evaluation_metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
        
        self.confusion_matrix = cm
        self.feature_importance = self.gb_model.get_feature_importance()
        self.history = lstm_history
        
        print(f"Model trained. Accuracy: {accuracy:.4f}, F1 Score: {f1:.4f}")
        
        return self
    
    def predict(self, X):
        """
        Generate predictions for new data.
        
        Parameters:
        -----------
        X : tuple
            Tuple containing (sequence_features, flat_features) for prediction.
            
        Returns:
        --------
        tuple
            (predicted_labels, confidence_scores) tuple.
        """
        # Unpack features
        X_seq, X_flat = X
        
        # Get LSTM predictions and probabilities
        lstm_probs = self.lstm_model.predict_proba(X_seq)
        
        # Combine LSTM probabilities with flat features for Gradient Boosting
        X_gb = np.hstack([X_flat, lstm_probs])
        
        # Get final predictions and probabilities
        predictions, probabilities = self.gb_model.predict(X_gb)
        
        # Get confidence scores (maximum probability for each prediction)
        confidence_scores = np.max(probabilities, axis=1)
        
        return predictions, confidence_scores
    
    def predict_labels(self, X):
        """
        Generate class labels for new data.
        
        Parameters:
        -----------
        X : tuple
            Tuple containing (sequence_features, flat_features) for prediction.
            
        Returns:
        --------
        numpy.ndarray
            Predicted class labels.
        """
        predictions, _ = self.predict(X)
        return predictions
    
    def predict_proba(self, X):
        """
        Generate class probabilities for new data.
        
        Parameters:
        -----------
        X : tuple
            Tuple containing (sequence_features, flat_features) for prediction.
            
        Returns:
        --------
        numpy.ndarray
            Predicted class probabilities.
        """
        # Unpack features
        X_seq, X_flat = X
        
        # Get LSTM predictions and probabilities
        lstm_probs = self.lstm_model.predict_proba(X_seq)
        
        # Combine LSTM probabilities with flat features for Gradient Boosting
        X_gb = np.hstack([X_flat, lstm_probs])
        
        # Get final probabilities
        _, probabilities = self.gb_model.predict(X_gb)
        
        return probabilities
    
    def save(self, filepath='hybrid_model.pkl'):
        """
        Save the model to a file.
        
        Parameters:
        -----------
        filepath : str, default='hybrid_model.pkl'
            Path to save the model.
        """
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
    
    @staticmethod
    def load(filepath='hybrid_model.pkl'):
        """
        Load a model from a file.
        
        Parameters:
        -----------
        filepath : str, default='hybrid_model.pkl'
            Path to load the model from.
            
        Returns:
        --------
        HybridModel
            Loaded model instance.
        """
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        return model
