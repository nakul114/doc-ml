import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pickle
import os

class LSTMModel:
    """
    LSTM model for processing sequential symptom data.
    """
    def __init__(self, num_features, num_classes, sequence_length=5, lstm_units=64, dropout_rate=0.3):
        """
        Initialize the LSTM model.
        
        Args:
            num_features: Number of features (symptoms)
            num_classes: Number of classes (diseases)
            sequence_length: Length of the symptom sequence
            lstm_units: Number of LSTM units
            dropout_rate: Dropout rate for regularization
        """
        self.num_features = num_features
        self.num_classes = num_classes
        self.sequence_length = sequence_length
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.model = self._build_model()
        
    def _build_model(self):
        """
        Build the LSTM model architecture.
        
        Returns:
            Compiled LSTM model
        """
        try:
            # Create sequential model
            model = Sequential()
            
            # First LSTM layer
            model.add(LSTM(self.lstm_units, 
                          input_shape=(self.sequence_length, self.num_features + 1),
                          return_sequences=True))
            model.add(BatchNormalization())
            model.add(Dropout(self.dropout_rate))
            
            # Second LSTM layer
            model.add(LSTM(self.lstm_units))
            model.add(BatchNormalization())
            model.add(Dropout(self.dropout_rate))
            
            # Dense layers
            model.add(Dense(128, activation='relu'))
            model.add(BatchNormalization())
            model.add(Dropout(self.dropout_rate))
            
            model.add(Dense(64, activation='relu'))
            model.add(BatchNormalization())
            model.add(Dropout(self.dropout_rate/2))
            
            # Output layer
            model.add(Dense(self.num_classes, activation='softmax'))
            
            # Compile model with simpler optimizer for compatibility
            model.compile(
                optimizer='adam',
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            
            return model
        except Exception as e:
            print(f"Error building LSTM model: {e}")
            # Return a very simple model as a fallback
            simple_model = Sequential([
                Dense(self.num_classes, activation='softmax', 
                     input_shape=(self.sequence_length, self.num_features + 1))
            ])
            simple_model.compile(
                optimizer='adam',
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            return simple_model
    
    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=5, batch_size=32):
        """
        Train the LSTM model.
        
        Args:
            X_train: Training feature sequences
            y_train: Training target values
            X_val: Validation feature sequences
            y_val: Validation target values
            epochs: Number of epochs for training
            batch_size: Batch size for training
            
        Returns:
            Training history
        """
        try:
            # Set up early stopping
            early_stopping = EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss', 
                patience=3,
                restore_best_weights=True
            )
            
            # Create validation data if provided
            validation_data = None
            if X_val is not None and y_val is not None:
                validation_data = (X_val, y_val)
            
            # Train the model with reduced epochs for faster training
            history = self.model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=batch_size,
                validation_data=validation_data,
                callbacks=[early_stopping],
                verbose=1
            )
            
            return history.history
        except Exception as e:
            print(f"Error training LSTM model: {e}")
            # Return empty history as fallback
            return {'accuracy': [0], 'loss': [0]}
    
    def predict(self, X):
        """
        Generate class predictions for new data.
        
        Args:
            X: Input feature sequences
            
        Returns:
            Predicted class labels
        """
        try:
            probabilities = self.model.predict(X)
            return np.argmax(probabilities, axis=1)
        except Exception as e:
            print(f"Error in LSTM prediction: {e}")
            # Return zeros as fallback
            return np.zeros(X.shape[0], dtype=int)
    
    def predict_proba(self, X):
        """
        Generate class probabilities for new data.
        
        Args:
            X: Input feature sequences
            
        Returns:
            Predicted class probabilities
        """
        try:
            return self.model.predict(X)
        except Exception as e:
            print(f"Error in LSTM probability prediction: {e}")
            # Return uniform probabilities as fallback
            return np.ones((X.shape[0], self.num_classes)) / self.num_classes

class GradientBoostingModel:
    """
    Gradient Boosting model for classification enhancement.
    """
    def __init__(self, num_features, num_classes, learning_rate=0.1, n_estimators=100, max_depth=5):
        """
        Initialize the Gradient Boosting model.
        
        Args:
            num_features: Number of features (symptoms)
            num_classes: Number of classes (diseases)
            learning_rate: Learning rate for the XGBoost model
            n_estimators: Number of estimators (trees) for the XGBoost model
            max_depth: Maximum depth of each tree
        """
        self.num_features = num_features
        self.num_classes = num_classes
        
        # Initialize the XGBoost model with minimal parameters for compatibility
        self.model = xgb.XGBClassifier(
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            max_depth=max_depth,
            objective='multi:softprob',
            random_state=42
        )
        
    def train(self, X_train, y_train):
        """
        Train the Gradient Boosting model.
        
        Args:
            X_train: Training feature matrix
            y_train: Training target values
            
        Returns:
            Trained model instance
        """
        try:
            # Train the model with minimal parameters for compatibility
            self.model.fit(X_train, y_train)
            return self
        except Exception as e:
            print(f"Error training Gradient Boosting model: {e}")
            # Try simpler fallback
            try:
                self.model = xgb.XGBClassifier(use_label_encoder=False)
                self.model.fit(X_train, y_train)
                return self
            except Exception as e2:
                print(f"Error in fallback Gradient Boosting training: {e2}")
                # Return self anyway, predict will handle errors
                return self
    
    def predict(self, X):
        """
        Generate predictions for new data.
        
        Args:
            X: Input feature matrix
            
        Returns:
            Tuple of (predicted_labels, probability_matrix)
        """
        try:
            # Get predicted probabilities
            probabilities = self.model.predict_proba(X)
            
            # Get predicted labels
            predictions = np.argmax(probabilities, axis=1)
            
            return predictions, probabilities
        except Exception as e:
            print(f"Error in Gradient Boosting prediction: {e}")
            # Return zeros as fallback
            fallback_preds = np.zeros(X.shape[0], dtype=int)
            fallback_probs = np.ones((X.shape[0], self.num_classes)) / self.num_classes
            return fallback_preds, fallback_probs
    
    def get_feature_importance(self):
        """
        Get feature importance from the model.
        
        Returns:
            Feature importance values
        """
        try:
            return self.model.feature_importances_
        except:
            # Return uniform importance if not available
            return np.ones(self.num_features) / self.num_features

class HybridLSTMGBModel:
    """
    Hybrid model combining LSTM and Gradient Boosting for medication recommendation.
    """
    def __init__(self, num_features, num_classes, sequence_length=5, lstm_units=64, dropout_rate=0.3):
        """
        Initialize the hybrid model.
        
        Args:
            num_features: Number of features (symptoms)
            num_classes: Number of classes (diseases)
            sequence_length: Length of the symptom sequence
            lstm_units: Number of LSTM units
            dropout_rate: Dropout rate for regularization
        """
        self.num_features = num_features
        self.num_classes = num_classes
        self.sequence_length = sequence_length
        
        # Initialize component models
        self.lstm_model = LSTMModel(
            num_features=num_features, 
            num_classes=num_classes, 
            sequence_length=sequence_length,
            lstm_units=lstm_units,
            dropout_rate=dropout_rate
        )
        
        # The GB model's number of features will include both the original features
        # and the LSTM output probabilities (num_classes)
        self.gb_model = GradientBoostingModel(
            num_features=num_features + num_classes,
            num_classes=num_classes
        )
        
        # Placeholder for model metrics
        self.evaluation_metrics = None
        self.confusion_matrix = None
        self.feature_importance = None
        self.history = None
        
    def train_hybrid(self, X_train_hybrid, y_train, X_test_hybrid, y_test, verbose=1):
        """
        Train the hybrid model.
        
        Args:
            X_train_hybrid: Tuple containing (sequence_features, flat_features) for training
            y_train: Target labels for training
            X_test_hybrid: Tuple containing (sequence_features, flat_features) for testing
            y_test: Target labels for testing
            verbose: Verbosity level
            
        Returns:
            Evaluation metrics dictionary
        """
        try:
            # Unpack features
            X_seq_train, X_flat_train = X_train_hybrid
            X_seq_test, X_flat_test = X_test_hybrid
            
            # Train LSTM model
            if verbose:
                print("Training LSTM model...")
                
            lstm_history = self.lstm_model.train(
                X_seq_train, y_train, 
                X_seq_test, y_test,
                epochs=5,  # Reduce epochs for quicker training
                batch_size=32
            )
            
            # Get LSTM predictions
            lstm_probs_train = self.lstm_model.predict_proba(X_seq_train)
            lstm_probs_test = self.lstm_model.predict_proba(X_seq_test)
            
            # Combine LSTM probabilities with flat features for Gradient Boosting
            X_gb_train = np.hstack([X_flat_train, lstm_probs_train])
            X_gb_test = np.hstack([X_flat_test, lstm_probs_test])
            
            # Train Gradient Boosting model
            if verbose:
                print("Training Gradient Boosting model...")
                
            self.gb_model.train(X_gb_train, y_train)
            
            # Get final predictions
            y_pred, _ = self.predict(X_test_hybrid)
            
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
            
            if verbose:
                print(f"Model trained. Accuracy: {accuracy:.4f}, F1 Score: {f1:.4f}")
            
            return self.evaluation_metrics
            
        except Exception as e:
            print(f"Error training hybrid model: {e}")
            # Set default metrics as fallback
            self.evaluation_metrics = {
                'accuracy': 0,
                'precision': 0,
                'recall': 0,
                'f1': 0
            }
            self.confusion_matrix = np.zeros((self.num_classes, self.num_classes))
            self.feature_importance = np.ones(self.num_features) / self.num_features
            self.history = {'accuracy': [0], 'loss': [0]}
            
            return self.evaluation_metrics
    
    def predict(self, X_hybrid):
        """
        Make predictions using the hybrid model.
        
        Args:
            X_hybrid: Tuple containing (sequence_features, flat_features) for prediction
            
        Returns:
            Tuple of (predicted_classes, confidence_scores)
        """
        try:
            # Unpack features
            X_seq, X_flat = X_hybrid
            
            # Get LSTM predictions and probabilities
            lstm_probs = self.lstm_model.predict_proba(X_seq)
            
            # Combine LSTM probabilities with flat features for Gradient Boosting
            X_gb = np.hstack([X_flat, lstm_probs])
            
            # Get final predictions and probabilities
            predicted_classes, probabilities = self.gb_model.predict(X_gb)
            
            # Get confidence scores (maximum probability for each prediction)
            confidence_scores = np.max(probabilities, axis=1)
            
            return predicted_classes, confidence_scores
            
        except Exception as e:
            print(f"Error in hybrid prediction: {e}")
            # Return zeros as fallback
            return np.zeros(X_hybrid[0].shape[0], dtype=int), np.zeros(X_hybrid[0].shape[0])
    
    def evaluate(self, X_test_hybrid, y_test):
        """
        Evaluate the hybrid model.
        
        Args:
            X_test_hybrid: Test feature data (tuple of sequence and flat features)
            y_test: Test labels
        
        Returns:
            Evaluation metrics dictionary
        """
        try:
            # Make predictions
            y_pred, _ = self.predict(X_test_hybrid)
            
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
            
        except Exception as e:
            print(f"Error evaluating hybrid model: {e}")
            # Return default metrics as fallback
            default_metrics = {
                'accuracy': 0,
                'precision': 0,
                'recall': 0,
                'f1': 0,
                'confusion_matrix': np.zeros((self.num_classes, self.num_classes))
            }
            return default_metrics
    
    def save_models(self, model_dir="./models"):
        """
        Save trained models to disk.
        
        Args:
            model_dir: Directory to save models in
        """
        try:
            # Create directory if it doesn't exist
            os.makedirs(model_dir, exist_ok=True)
            
            # Save the entire hybrid model using pickle instead of joblib for better TensorFlow compatibility
            with open(os.path.join(model_dir, "hybrid_lstm_gb_model.pkl"), 'wb') as f:
                pickle.dump(self, f)
                
            print(f"Model saved to {os.path.join(model_dir, 'hybrid_lstm_gb_model.pkl')}")
                
        except Exception as e:
            print(f"Error saving models: {e}")
    
    def load_models(self, model_path="./models/hybrid_lstm_gb_model.pkl"):
        """
        Load trained models from disk.
        
        Args:
            model_path: Path to the saved model
        
        Returns:
            Whether loading was successful
        """
        try:
            # Load the model
            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    loaded_model = pickle.load(f)
                
                # Transfer attributes from loaded model
                self.lstm_model = loaded_model.lstm_model
                self.gb_model = loaded_model.gb_model
                self.evaluation_metrics = loaded_model.evaluation_metrics
                self.confusion_matrix = loaded_model.confusion_matrix
                self.feature_importance = loaded_model.feature_importance
                self.history = loaded_model.history
                
                print(f"Model loaded from {model_path}")
                return True
            else:
                print(f"Model file {model_path} does not exist")
                return False
                
        except Exception as e:
            print(f"Error loading models: {e}")
            return False

def train_hybrid_model(X_train_hybrid, X_test_hybrid, y_train, y_test, num_classes):
    """
    Train a new hybrid LSTM-GB model with the given data.
    
    Args:
        X_train_hybrid: Training feature data (tuple of sequence and flat features)
        X_test_hybrid: Testing feature data (tuple of sequence and flat features)
        y_train: Training labels
        y_test: Testing labels
        num_classes: Number of classes (diseases)
    
    Returns:
        Trained HybridLSTMGBModel
    """
    try:
        # Get number of symptoms from feature dimension (flat features)
        num_symptoms = X_train_hybrid[1].shape[1]
        
        # Initialize model
        model = HybridLSTMGBModel(
            num_features=num_symptoms,
            num_classes=num_classes,
            sequence_length=X_train_hybrid[0].shape[1]  # Get sequence length from data
        )
        
        # Train model
        model.train_hybrid(X_train_hybrid, y_train, X_test_hybrid, y_test)
        
        return model
        
    except Exception as e:
        print(f"Error in train_hybrid_model: {e}")
        # Return a basic model as fallback
        model = HybridLSTMGBModel(
            num_features=X_train_hybrid[1].shape[1],
            num_classes=num_classes
        )
        return model

def load_or_train_hybrid_model(X_train_hybrid, X_test_hybrid, y_train, y_test, num_classes, model_path="models/hybrid_lstm_gb_model.pkl"):
    """
    Load a trained hybrid LSTM-GB model if it exists, or train a new one.
    
    Args:
        X_train_hybrid: Training feature data (tuple of sequence and flat features)
        X_test_hybrid: Testing feature data (tuple of sequence and flat features)
        y_train: Training labels
        y_test: Testing labels
        num_classes: Number of classes (diseases)
        model_path: Path to the saved model
    
    Returns:
        Loaded or trained HybridLSTMGBModel
    """
    try:
        # Create the model directory if it doesn't exist
        model_dir = os.path.dirname(model_path)
        os.makedirs(model_dir, exist_ok=True)
        
        # Check if model file exists
        if os.path.exists(model_path):
            print(f"Found existing model at {model_path}")
            
            # Initialize a new model for loading
            num_features = X_train_hybrid[1].shape[1]
            model = HybridLSTMGBModel(
                num_features=num_features,
                num_classes=num_classes,
                sequence_length=X_train_hybrid[0].shape[1]
            )
            
            # Try to load the model
            if model.load_models(model_path):
                print("Successfully loaded trained hybrid LSTM-GB model")
                return model
            else:
                print("Failed to load model, training new one...")
        else:
            print(f"No existing model found at {model_path}, training new one...")
        
        # Train new model
        model = train_hybrid_model(X_train_hybrid, X_test_hybrid, y_train, y_test, num_classes)
        
        # Save model
        model.save_models(model_dir)
        
        return model
        
    except Exception as e:
        print(f"Error in load_or_train_hybrid_model: {e}")
        print("Training new model due to loading error...")
        
        # Train new model as fallback
        return train_hybrid_model(X_train_hybrid, X_test_hybrid, y_train, y_test, num_classes)