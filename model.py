import numpy as np
import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import xgboost as xgb

class HybridModel:
    """
    Hybrid model combining RandomForest and XGBoost for medication recommendation
    """
    
    def __init__(self, num_classes, num_symptoms=None, random_state=42):
        """
        Initialize the hybrid model
        
        Args:
            num_classes: Number of disease classes to predict
            num_symptoms: Number of unique symptoms in the dataset
            random_state: Random seed for reproducibility
        """
        self.num_classes = num_classes
        self.num_symptoms = num_symptoms
        self.random_state = random_state
        
        # Initialize component models
        self.rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=random_state,
            class_weight='balanced'
        )
        
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            objective='multi:softprob',
            random_state=random_state
        )
        
        # Placeholder for model metrics
        self.evaluation_metrics = None
        self.confusion_matrix = None
        self.feature_importance = None
        self.history = {'accuracy': [], 'val_accuracy': [], 'loss': [], 'val_loss': []}
        
    def train_hybrid(self, X_train, y_train, X_test, y_test, verbose=1):
        """
        Train both Random Forest and XGBoost models
        
        Args:
            X_train: Training feature data
            y_train: Training labels
            X_test: Testing feature data
            y_test: Testing labels
            verbose: Verbosity level
        
        Returns:
            dict: Training results
        """
        # Train Random Forest model
        if verbose:
            print("Training Random Forest model...")
        self.rf_model.fit(X_train, y_train)
        
        # Get Random Forest predictions
        rf_probs = self.rf_model.predict_proba(X_train)
        
        # Combine original features with Random Forest probabilities for XGBoost
        X_train_combined = np.hstack([X_train, rf_probs])
        X_test_combined = np.hstack([X_test, self.rf_model.predict_proba(X_test)])
        
        # Train XGBoost model
        if verbose:
            print("Training XGBoost model...")
        
        # Train XGBoost model with the most basic parameters for maximum compatibility
        self.xgb_model.fit(X_train_combined, y_train)
        
        # Store the feature importance
        self.feature_importance = self.rf_model.feature_importances_
        
        # Create simple history with final accuracy
        final_accuracy = accuracy_score(y_test, self.predict(X_test)[0])
        self.history = {
            'accuracy': [final_accuracy],
            'val_accuracy': [final_accuracy],
            'loss': [0.5],  # Placeholder value
            'val_loss': [0.5]  # Placeholder value
        }
        
        # Evaluate the model
        y_pred = self.predict(X_test)[0]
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
        
        if verbose:
            print(f"Model trained. Accuracy: {accuracy:.4f}, F1 Score: {f1:.4f}")
        
        return self.evaluation_metrics
    
    def predict(self, X_features):
        """
        Make predictions using both models and combine results
        
        Args:
            X_features: Input feature data for prediction
        
        Returns:
            tuple: Combined predictions and confidence scores
        """
        # Get Random Forest predictions
        rf_probs = self.rf_model.predict_proba(X_features)
        
        # Combine original features with Random Forest probabilities
        X_combined = np.hstack([X_features, rf_probs])
        
        # Get XGBoost predictions
        xgb_probs = self.xgb_model.predict_proba(X_combined)
        
        # Get predicted classes
        predicted_classes = np.argmax(xgb_probs, axis=1)
        
        # Get confidence scores (maximum probability for each prediction)
        confidence_scores = np.max(xgb_probs, axis=1)
        
        return predicted_classes, confidence_scores
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the hybrid model
        
        Args:
            X_test: Test feature data
            y_test: Test labels
        
        Returns:
            dict: Evaluation metrics
        """
        # Make predictions
        y_pred, _ = self.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        cm = confusion_matrix(y_test, y_pred)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm
        }
        
        self.evaluation_metrics = metrics
        self.confusion_matrix = cm
        
        return metrics
    
    def save_models(self, model_dir="./models"):
        """
        Save trained models to disk
        
        Args:
            model_dir: Directory to save models in
        """
        # Create directory if it doesn't exist
        os.makedirs(model_dir, exist_ok=True)
        
        # Save models
        joblib.dump(self.rf_model, os.path.join(model_dir, "rf_model.pkl"))
        joblib.dump(self.xgb_model, os.path.join(model_dir, "xgb_model.pkl"))
        
        # Save the entire hybrid model
        joblib.dump(self, os.path.join(model_dir, "hybrid_model.pkl"))
    
    def load_models(self, model_dir="./models"):
        """
        Load trained models from disk
        
        Args:
            model_dir: Directory where models are saved
        
        Returns:
            bool: Whether loading was successful
        """
        try:
            # Load individual models
            rf_path = os.path.join(model_dir, "rf_model.pkl")
            xgb_path = os.path.join(model_dir, "xgb_model.pkl")
            
            if os.path.exists(rf_path) and os.path.exists(xgb_path):
                self.rf_model = joblib.load(rf_path)
                self.xgb_model = joblib.load(xgb_path)
                return True
            else:
                return False
        except Exception as e:
            print(f"Error loading models: {e}")
            return False

def train_model(X_train, X_test, y_train, y_test, num_classes):
    """
    Train a new model with the given data
    
    Args:
        X_train: Training feature data
        X_test: Testing feature data
        y_train: Training labels
        y_test: Testing labels
        num_classes: Number of classes (diseases)
    
    Returns:
        HybridModel: Trained model
    """
    # Get number of symptoms from feature dimension
    num_symptoms = X_train.shape[1]
    
    # Initialize model
    model = HybridModel(
        num_classes=num_classes,
        num_symptoms=num_symptoms
    )
    
    # Train model
    model.train_hybrid(X_train, y_train, X_test, y_test)
    
    return model

def load_or_train_model(X_train, X_test, y_train, y_test, num_classes, model_path="models/hybrid_model.pkl"):
    """
    Load a trained model if it exists, or train a new one
    
    Args:
        X_train: Training feature data
        X_test: Testing feature data
        y_train: Training labels
        y_test: Testing labels
        num_classes: Number of classes (diseases)
        model_path: Path to the saved model
    
    Returns:
        HybridModel: Loaded or trained model
    """
    try:
        # Check if model file exists
        if os.path.exists(model_path):
            # Load model
            model = joblib.load(model_path)
            print("Loaded trained model from disk")
            return model
        else:
            # Train new model
            print("Training new model...")
            model = train_model(X_train, X_test, y_train, y_test, num_classes)
            
            # Save model
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            joblib.dump(model, model_path)
            print("Model trained and saved to disk")
            
            return model
    except Exception as e:
        print(f"Error loading or training model: {e}")
        # Train new model if loading fails
        print("Training new model due to loading error...")
        model = train_model(X_train, X_test, y_train, y_test, num_classes)
        return model