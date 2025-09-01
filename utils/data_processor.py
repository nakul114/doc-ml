import pandas as pd
import numpy as np
import re
import ast
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

class DataProcessor:
    """
    Class for processing the health dataset for model training and prediction.
    """
    def __init__(self, data):
        """
        Initialize the DataProcessor with the raw dataset.
        
        Parameters:
        -----------
        data : pandas.DataFrame
            The raw health dataset.
        """
        self.data = data
        self.processed_data = None
        self.label_encoder = LabelEncoder()
        
    def preprocess(self):
        """
        Preprocess the raw dataset.
        
        Returns:
        --------
        pandas.DataFrame
            The preprocessed dataset.
        """
        # Create a copy of the data
        df = self.data.copy()
        
        # Convert the 'All_Symptoms' column from string to list if it's a string
        df['All_Symptoms'] = df['All_Symptoms'].apply(self._convert_to_list)
        
        # Convert the 'Symptoms_with_Severity' column from string to list if it's a string
        df['Symptoms_with_Severity'] = df['Symptoms_with_Severity'].apply(self._convert_to_list)
        
        # Convert the 'Medication' column from string to list if it's a string
        df['Medication'] = df['Medication'].apply(self._convert_to_list)
        
        # Fill NaN values in symptoms with empty lists
        df['All_Symptoms'] = df['All_Symptoms'].apply(lambda x: [] if pd.isna(x).any() else x)
        df['Symptoms_with_Severity'] = df['Symptoms_with_Severity'].apply(lambda x: [] if pd.isna(x).any() else x)
        
        # Fill NaN values in individual symptom columns with empty strings
        for col in ['Symptom_1', 'Symptom_2', 'Symptom_3', 'Symptom_4']:
            if col in df.columns:
                df[col] = df[col].fillna('')
        
        # Fill NaN values in precaution columns with empty strings
        for col in ['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']:
            if col in df.columns:
                df[col] = df[col].fillna('')
        
        # Encode the 'Disease' column
        df['Disease_Encoded'] = self.label_encoder.fit_transform(df['Disease'])
        
        self.processed_data = df
        return df
    
    def _convert_to_list(self, value):
        """
        Convert a string representation of a list to an actual list.
        
        Parameters:
        -----------
        value : str or list
            The value to convert.
            
        Returns:
        --------
        list
            The converted list.
        """
        if pd.isna(value):
            return []
        
        if isinstance(value, list):
            return value
        
        try:
            # Try to evaluate the string as a Python expression (list)
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            # If it's not a valid Python expression, return it as a single-item list
            return [value]
    
    def get_medications_for_disease(self, disease):
        """
        Get recommended medications for a specific disease.
        
        Parameters:
        -----------
        disease : str
            The disease to get medications for.
            
        Returns:
        --------
        list
            List of recommended medications.
        """
        if self.processed_data is None:
            self.preprocess()
            
        # Filter data for the specified disease
        disease_data = self.processed_data[self.processed_data['Disease'] == disease]
        
        if len(disease_data) == 0:
            return []
        
        # Get medications
        medications = disease_data['Medication'].iloc[0]
        
        # If medications is a string that looks like a list, convert it
        if isinstance(medications, str) and medications.startswith('[') and medications.endswith(']'):
            try:
                medications = ast.literal_eval(medications)
            except:
                medications = [medications]
                
        return medications
    
    def get_precautions_for_disease(self, disease):
        """
        Get recommended precautions for a specific disease.
        
        Parameters:
        -----------
        disease : str
            The disease to get precautions for.
            
        Returns:
        --------
        list
            List of recommended precautions.
        """
        if self.processed_data is None:
            self.preprocess()
            
        # Filter data for the specified disease
        disease_data = self.processed_data[self.processed_data['Disease'] == disease]
        
        if len(disease_data) == 0:
            return []
        
        # Get precautions
        precautions = []
        for i in range(1, 5):
            col = f'Precaution_{i}'
            if col in disease_data.columns:
                precaution = disease_data[col].iloc[0]
                if precaution and not pd.isna(precaution):
                    precautions.append(precaution)
                
        return precautions
    
    def get_train_test_split(self, test_size=0.2, random_state=42):
        """
        Split the processed data into training and testing sets.
        
        Parameters:
        -----------
        test_size : float, default=0.2
            The proportion of the dataset to include in the test split.
        random_state : int, default=42
            Controls the shuffling applied to the data before applying the split.
            
        Returns:
        --------
        tuple
            (X_train, X_test, y_train, y_test) split of the data.
        """
        if self.processed_data is None:
            self.preprocess()
            
        # Extract features (symptoms) and target (disease)
        X = self.processed_data[['All_Symptoms', 'Symptoms_with_Severity']]
        y = self.processed_data['Disease_Encoded']
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        return X_train, X_test, y_train, y_test
