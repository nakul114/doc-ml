import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
import tensorflow as tf

class FeatureEngineer:
    """
    Class for engineering features from the health dataset for model training and prediction.
    """
    def __init__(self, processed_data, max_symptoms=10):
        """
        Initialize the FeatureEngineer with processed data.
        
        Parameters:
        -----------
        processed_data : pandas.DataFrame
            The preprocessed health dataset.
        max_symptoms : int, default=10
            The maximum number of symptoms to consider per sample.
        """
        self.data = processed_data
        self.max_symptoms = max_symptoms
        self.sequence_length = max_symptoms
        self.all_unique_symptoms = self._get_all_unique_symptoms()
        self.symptom_to_index = {symptom: i for i, symptom in enumerate(self.all_unique_symptoms)}
        self.feature_names = self.all_unique_symptoms
        self.label_encoder = LabelEncoder()
        
    def _get_all_unique_symptoms(self):
        """
        Extract all unique symptoms from the dataset.
        
        Returns:
        --------
        list
            List of all unique symptoms.
        """
        all_symptoms = []
        
        # Extract symptoms from All_Symptoms column
        for symptoms_list in self.data['All_Symptoms']:
            if isinstance(symptoms_list, list):
                all_symptoms.extend([s.strip() if isinstance(s, str) else s for s in symptoms_list if not pd.isna(s)])
        
        # Get unique symptoms
        unique_symptoms = sorted(list(set([s for s in all_symptoms if isinstance(s, str)])))
        
        return unique_symptoms
    
    def _process_symptoms_with_severity(self, symptoms_with_severity):
        """
        Process the symptoms with severity information.
        
        Parameters:
        -----------
        symptoms_with_severity : list
            List of (symptom, severity) tuples.
            
        Returns:
        --------
        dict
            Dictionary mapping symptoms to their severity.
        """
        result = {}
        
        if not symptoms_with_severity or not isinstance(symptoms_with_severity, list):
            return result
            
        for item in symptoms_with_severity:
            if isinstance(item, tuple) and len(item) == 2:
                symptom, severity = item
                # Clean the symptom string
                if isinstance(symptom, str):
                    symptom = symptom.strip()
                    
                # Set severity to a default value if it's None or NaN
                if severity is None or (isinstance(severity, float) and np.isnan(severity)):
                    severity = 3  # Default moderate severity
                    
                result[symptom] = severity
                
        return result
    
    def _create_sequence_features(self, symptoms_list, symptoms_with_severity_dict):
        """
        Create sequence features from the list of symptoms and their severity.
        
        Parameters:
        -----------
        symptoms_list : list
            List of symptoms.
        symptoms_with_severity_dict : dict
            Dictionary mapping symptoms to their severity.
            
        Returns:
        --------
        numpy.ndarray
            Sequence feature matrix.
        """
        # Initialize empty sequence with zeros (one-hot encoded symptoms with severity)
        sequence = np.zeros((self.max_symptoms, len(self.all_unique_symptoms) + 1))
        
        # Fill in the sequence with symptoms and their severity
        for i, symptom in enumerate(symptoms_list[:self.max_symptoms]):
            if isinstance(symptom, str) and symptom.strip() in self.symptom_to_index:
                symptom_idx = self.symptom_to_index[symptom.strip()]
                sequence[i, symptom_idx] = 1  # Set the symptom present flag to 1
                
                # Set the severity value (last column)
                severity = symptoms_with_severity_dict.get(symptom.strip(), 3)  # Default to 3 if not found
                sequence[i, -1] = float(severity) / 5.0  # Normalize severity to [0, 1]
        
        return sequence
    
    def _create_flat_features(self, symptoms_list, symptoms_with_severity_dict):
        """
        Create flat features from the list of symptoms and their severity.
        
        Parameters:
        -----------
        symptoms_list : list
            List of symptoms.
        symptoms_with_severity_dict : dict
            Dictionary mapping symptoms to their severity.
            
        Returns:
        --------
        numpy.ndarray
            Flat feature vector.
        """
        # Initialize feature vector with zeros (one-hot encoded symptoms)
        features = np.zeros(len(self.all_unique_symptoms))
        
        # Fill in the features with symptoms
        for symptom in symptoms_list:
            if isinstance(symptom, str) and symptom.strip() in self.symptom_to_index:
                symptom_idx = self.symptom_to_index[symptom.strip()]
                
                # Set the feature value to the normalized severity or 1 if severity not available
                severity = symptoms_with_severity_dict.get(symptom.strip(), 3)
                features[symptom_idx] = float(severity) / 5.0  # Normalize severity to [0, 1]
        
        return features
    
    def prepare_data(self, test_size=0.2, random_state=42):
        """
        Prepare the data for model training and evaluation.
        
        Parameters:
        -----------
        test_size : float, default=0.2
            The proportion of the dataset to include in the test split.
        random_state : int, default=42
            Controls the shuffling applied to the data before applying the split.
            
        Returns:
        --------
        tuple
            (X_train, X_test, y_train, y_test, feature_names, label_encoder) tuple.
        """
        # Initialize arrays to store features and targets
        sequence_features = []
        flat_features = []
        targets = []
        
        # Process each sample
        for _, row in self.data.iterrows():
            # Get symptoms and severity information
            symptoms_list = row['All_Symptoms'] if isinstance(row['All_Symptoms'], list) else []
            symptoms_with_severity = row['Symptoms_with_Severity'] if isinstance(row['Symptoms_with_Severity'], list) else []
            
            # Process symptoms with severity
            symptoms_with_severity_dict = self._process_symptoms_with_severity(symptoms_with_severity)
            
            # Create sequence features
            seq_features = self._create_sequence_features(symptoms_list, symptoms_with_severity_dict)
            sequence_features.append(seq_features)
            
            # Create flat features
            flat_feat = self._create_flat_features(symptoms_list, symptoms_with_severity_dict)
            flat_features.append(flat_feat)
            
            # Store the target
            targets.append(row['Disease_Encoded'])
        
        # Convert lists to numpy arrays
        sequence_features = np.array(sequence_features)
        flat_features = np.array(flat_features)
        targets = np.array(targets)
        
        # Encode labels if not already encoded
        if not all(isinstance(t, int) or isinstance(t, np.integer) for t in targets):
            targets = self.label_encoder.fit_transform(targets)
        
        # Split the data
        X_seq_train, X_seq_test, X_flat_train, X_flat_test, y_train, y_test = train_test_split(
            sequence_features, flat_features, targets, 
            test_size=test_size, random_state=random_state, stratify=targets
        )
        
        # Combine sequence and flat features into a tuple
        X_train = (X_seq_train, X_flat_train)
        X_test = (X_seq_test, X_flat_test)
        
        return X_train, X_test, y_train, y_test, self.feature_names, self.label_encoder
    
    def prepare_prediction_input(self, symptoms, symptom_severity=None):
        """
        Prepare input data for prediction.
        
        Parameters:
        -----------
        symptoms : list
            List of symptoms.
        symptom_severity : dict, optional
            Dictionary mapping symptoms to their severity.
            
        Returns:
        --------
        tuple
            (sequence_features, flat_features) tuple for prediction.
        """
        # Default severity dictionary if not provided
        if symptom_severity is None:
            symptom_severity = {symptom: 3 for symptom in symptoms}  # Default to moderate severity
            
        # Create a dictionary to store (symptom, severity) pairs
        symptoms_with_severity_dict = {symptom: symptom_severity.get(symptom, 3) for symptom in symptoms}
        
        # Create sequence features
        sequence_features = self._create_sequence_features(symptoms, symptoms_with_severity_dict)
        
        # Create flat features
        flat_features = self._create_flat_features(symptoms, symptoms_with_severity_dict)
        
        # Add batch dimension
        sequence_features = np.expand_dims(sequence_features, axis=0)
        flat_features = np.expand_dims(flat_features, axis=0)
        
        return sequence_features, flat_features
