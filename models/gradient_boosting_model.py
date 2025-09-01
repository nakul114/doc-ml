import numpy as np
import xgboost as xgb
from sklearn.multiclass import OneVsRestClassifier

class GradientBoostingModel:
    """
    Gradient Boosting model for classification enhancement.
    """
    def __init__(self, num_features, num_classes, learning_rate=0.1, n_estimators=100, max_depth=5):
        """
        Initialize the Gradient Boosting model.
        
        Parameters:
        -----------
        num_features : int
            Number of features (symptoms).
        num_classes : int
            Number of classes (diseases).
        learning_rate : float, default=0.1
            Learning rate for the XGBoost model.
        n_estimators : int, default=100
            Number of estimators (trees) for the XGBoost model.
        max_depth : int, default=5
            Maximum depth of each tree.
        """
        self.num_features = num_features
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        
        # Initialize the base XGBoost model
        xgb_model = xgb.XGBClassifier(
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            max_depth=max_depth,
            objective='multi:softprob',
            eval_metric='mlogloss',
            use_label_encoder=False,
            tree_method='hist',  # Use 'hist' for faster training
            num_class=num_classes,
            verbosity=1
        )
        
        # Use OneVsRestClassifier for multi-class classification
        self.model = OneVsRestClassifier(xgb_model)
        
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train the Gradient Boosting model.
        
        Parameters:
        -----------
        X_train : numpy.ndarray
            Training feature matrix.
        y_train : numpy.ndarray
            Training target values.
        X_val : numpy.ndarray, optional
            Validation feature matrix.
        y_val : numpy.ndarray, optional
            Validation target values.
            
        Returns:
        --------
        self
            Trained model instance.
        """
        # Set up evaluation set if validation data is provided
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
        
        # Train the model
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set if len(eval_set) > 1 else None,
            verbose=True
        )
        
        return self
    
    def predict(self, X):
        """
        Generate predictions for new data.
        
        Parameters:
        -----------
        X : numpy.ndarray
            Input feature matrix.
            
        Returns:
        --------
        tuple
            (predicted_labels, probability_matrix) tuple.
        """
        # Get predicted probabilities
        try:
            # For OneVsRestClassifier wrapper
            probabilities = self.model.predict_proba(X)
        except:
            # For direct XGBoost model
            probabilities = self.model.predict(X)
        
        # Get predicted labels
        predictions = np.argmax(probabilities, axis=1)
        
        return predictions, probabilities
    
    def get_feature_importance(self):
        """
        Get feature importance from the XGBoost model.
        
        Returns:
        --------
        numpy.ndarray
            Feature importance values.
        """
        # Try to get feature importance from the model
        try:
            # For OneVsRestClassifier with XGBoost
            importances = []
            for estimator in self.model.estimators_:
                importances.append(estimator.feature_importances_)
            
            # Average importance across all estimators
            importance = np.mean(importances, axis=0)
            return importance
        except:
            # If feature importance is not available
            return np.ones(self.num_features)
