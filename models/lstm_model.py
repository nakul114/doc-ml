import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

class LSTMModel:
    """
    LSTM model for processing sequential symptom data.
    """
    def __init__(self, num_features, num_classes, sequence_length=10, lstm_units=64, dropout_rate=0.3):
        """
        Initialize the LSTM model.
        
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
        self.model = self._build_model()
        
    def _build_model(self):
        """
        Build the LSTM model architecture.
        
        Returns:
        --------
        tensorflow.keras.models.Model
            Compiled LSTM model.
        """
        # Input layer for symptom sequences (with severity)
        inputs = Input(shape=(self.sequence_length, self.num_features + 1))
        
        # LSTM layer
        x = LSTM(self.lstm_units, return_sequences=True)(inputs)
        x = BatchNormalization()(x)
        x = Dropout(self.dropout_rate)(x)
        
        # Second LSTM layer
        x = LSTM(self.lstm_units)(x)
        x = BatchNormalization()(x)
        x = Dropout(self.dropout_rate)(x)
        
        # Dense layers
        x = Dense(128, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(self.dropout_rate)(x)
        
        x = Dense(64, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(self.dropout_rate / 2)(x)
        
        # Output layer
        outputs = Dense(self.num_classes, activation='softmax')(x)
        
        # Create model
        model = Model(inputs=inputs, outputs=outputs)
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=20, batch_size=32):
        """
        Train the LSTM model.
        
        Parameters:
        -----------
        X_train : numpy.ndarray
            Training feature sequences.
        y_train : numpy.ndarray
            Training target values.
        X_val : numpy.ndarray, optional
            Validation feature sequences.
        y_val : numpy.ndarray, optional
            Validation target values.
        epochs : int, default=20
            Number of epochs for training.
        batch_size : int, default=32
            Batch size for training.
            
        Returns:
        --------
        dict
            Training history.
        """
        # Set up early stopping
        early_stopping = EarlyStopping(
            monitor='val_loss', 
            patience=5,
            restore_best_weights=True
        )
        
        # Create validation data if provided
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        # Train the model
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=[early_stopping],
            verbose=1
        )
        
        return history.history
    
    def predict(self, X):
        """
        Generate class predictions for new data.
        
        Parameters:
        -----------
        X : numpy.ndarray
            Input feature sequences.
            
        Returns:
        --------
        numpy.ndarray
            Predicted class labels.
        """
        probabilities = self.model.predict(X)
        return np.argmax(probabilities, axis=1)
    
    def predict_proba(self, X):
        """
        Generate class probabilities for new data.
        
        Parameters:
        -----------
        X : numpy.ndarray
            Input feature sequences.
            
        Returns:
        --------
        numpy.ndarray
            Predicted class probabilities.
        """
        return self.model.predict(X)
    
    def save(self, filepath):
        """
        Save the model to a file.
        
        Parameters:
        -----------
        filepath : str
            Path to save the model.
        """
        self.model.save(filepath)
    
    @staticmethod
    def load(filepath):
        """
        Load a model from a file.
        
        Parameters:
        -----------
        filepath : str
            Path to load the model from.
            
        Returns:
        --------
        LSTMModel
            Loaded model instance.
        """
        model = tf.keras.models.load_model(filepath)
        return model
