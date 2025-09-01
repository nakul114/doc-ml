import pandas as pd
import numpy as np
import ast
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

def load_data(file_path):
    """
    Load the dataset from the csv file
    
    Args:
        file_path: Path to the dataset
    
    Returns:
        DataFrame: Loaded dataset
    """
    try:
        data = pd.read_csv(file_path)
        return data
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def clean_data(df):
    """
    Clean the dataset by handling missing values, parsing lists, etc.
    
    Args:
        df: Input DataFrame
    
    Returns:
        DataFrame: Cleaned DataFrame
    """
    # Create a copy of the data
    data = df.copy()
    
    # Convert string representations of lists to actual lists
    for col in ['All_Symptoms', 'Symptoms_with_Severity', 'Medication']:
        if col in data.columns:
            data[col] = data[col].apply(lambda x: convert_to_list(x))
    
    # Fill NaN values in symptoms with empty lists
    data['All_Symptoms'] = data['All_Symptoms'].apply(lambda x: [] if pd.isna(x).any() else x)
    if 'Symptoms_with_Severity' in data.columns:
        data['Symptoms_with_Severity'] = data['Symptoms_with_Severity'].apply(lambda x: [] if pd.isna(x).any() else x)
    
    # Fill NaN values in individual symptom columns with empty strings
    for col in ['Symptom_1', 'Symptom_2', 'Symptom_3', 'Symptom_4']:
        if col in data.columns:
            data[col] = data[col].fillna('')
    
    # Fill NaN values in precaution columns with empty strings
    for col in ['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']:
        if col in data.columns:
            data[col] = data[col].fillna('')
    
    return data

def convert_to_list(value):
    """
    Convert a string representation of a list to an actual list
    
    Args:
        value: String or list to convert
    
    Returns:
        list: Converted list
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

def extract_features(df):
    """
    Extract and process features from the dataset
    
    Args:
        df: Input DataFrame
    
    Returns:
        tuple: X features, y labels, and feature metadata
    """
    # Get all unique symptoms
    all_symptoms = []
    for symptoms_list in df['All_Symptoms']:
        if isinstance(symptoms_list, list):
            all_symptoms.extend([s.strip() if isinstance(s, str) else s for s in symptoms_list if not pd.isna(s)])
    
    # Get unique symptoms
    unique_symptoms = sorted(list(set([s for s in all_symptoms if isinstance(s, str)])))
    
    # Create mapping from symptom to index
    symptom_to_index = {symptom: i for i, symptom in enumerate(unique_symptoms)}
    
    # Process symptoms with severity
    def process_symptoms_with_severity(symptoms_with_severity):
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
    
    # Initialize arrays to store features and targets
    X_features = []
    y_labels = []
    
    # Label encoder for diseases
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(df['Disease'])
    
    # Process each sample
    for i, row in df.iterrows():
        # Get symptoms and severity information
        symptoms_list = row['All_Symptoms'] if isinstance(row['All_Symptoms'], list) else []
        
        symptoms_with_severity_dict = {}
        if 'Symptoms_with_Severity' in df.columns:
            symptoms_with_severity = row['Symptoms_with_Severity'] if isinstance(row['Symptoms_with_Severity'], list) else []
            symptoms_with_severity_dict = process_symptoms_with_severity(symptoms_with_severity)
        
        # Create flat features (one-hot encoded symptoms with severity)
        features = np.zeros(len(unique_symptoms))
        
        # Fill in the features with symptoms
        for symptom in symptoms_list:
            if isinstance(symptom, str) and symptom.strip() in symptom_to_index:
                symptom_idx = symptom_to_index[symptom.strip()]
                
                # Set the feature value to the normalized severity or 1 if severity not available
                severity = symptoms_with_severity_dict.get(symptom.strip(), 3)
                features[symptom_idx] = float(severity) / 5.0  # Normalize severity to [0, 1]
        
        X_features.append(features)
        y_labels.append(y_encoded[i])
    
    # Convert lists to numpy arrays
    X_features = np.array(X_features)
    y_labels = np.array(y_labels)
    
    # Feature metadata
    feature_metadata = {
        'feature_names': unique_symptoms,
        'symptom_to_index': symptom_to_index,
        'label_encoder': label_encoder
    }
    
    return X_features, y_labels, feature_metadata

def split_dataset(X, y, test_size=0.2, random_state=42):
    """
    Split the dataset into training and testing sets
    
    Args:
        X: Input features
        y: Target labels
        test_size: Proportion of test set
        random_state: Random seed for reproducibility
    
    Returns:
        tuple: Training and testing data splits
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test

def prepare_sequence_data(X, sequence_length=5):
    """
    Prepare sequential data for LSTM model
    
    Args:
        X: Input features matrix
        sequence_length: Length of sequences to create
    
    Returns:
        numpy.ndarray: Formatted sequence data for LSTM
    """
    num_samples, num_features = X.shape
    
    # Create a sequence for each sample
    # For simplicity, we'll repeat the features with slight variations to simulate time-series
    X_seq = np.zeros((num_samples, sequence_length, num_features + 1))
    
    for i in range(num_samples):
        features = X[i, :]
        
        # Create sequence by adding a time component (index) and slightly varying the features
        for t in range(sequence_length):
            # Add time as an additional feature
            time_factor = (t + 1) / sequence_length
            
            # Base features with time decay or growth factor
            X_seq[i, t, :-1] = features * (0.8 + 0.4 * time_factor)
            
            # Add time as the last feature
            X_seq[i, t, -1] = time_factor
    
    return X_seq

def preprocess_pipeline(file_path, sequence_length=5):
    """
    Complete preprocessing pipeline for the dataset
    
    Args:
        file_path: Path to the dataset
        sequence_length: Length of sequences for LSTM
    
    Returns:
        tuple: Processed data and metadata
    """
    # Load data
    raw_data = load_data(file_path)
    if raw_data is None:
        return None, None, None, None, None, None, None, None
    
    # Clean data
    clean_df = clean_data(raw_data)
    
    # Extract features
    X, y, feature_metadata = extract_features(clean_df)
    
    # Create sequence data for LSTM
    X_seq = prepare_sequence_data(X, sequence_length)
    
    # Split data
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    X_seq_train, X_seq_test, _, _ = split_dataset(X_seq, y, test_size=len(X_test)/len(X))
    
    # Prepare data tuples for hybrid model
    X_train_hybrid = (X_seq_train, X_train)
    X_test_hybrid = (X_seq_test, X_test)
    
    return X_train_hybrid, X_test_hybrid, y_train, y_test, feature_metadata, clean_df, X_train, X_test

def process_user_input(symptoms, feature_metadata, sequence_length=5):
    """
    Process user input symptoms for prediction
    
    Args:
        symptoms: Dictionary mapping symptoms to severity values
        feature_metadata: Metadata about features
        sequence_length: Length of sequences for LSTM
    
    Returns:
        tuple: Processed input for model prediction (sequence features, flat features)
    """
    # Get symptom to index mapping
    symptom_to_index = feature_metadata['symptom_to_index']
    
    # Get number of features
    num_features = len(feature_metadata['feature_names'])
    
    # Create feature vector with zeros
    features = np.zeros(num_features)
    
    # Fill in the features with symptoms
    for symptom, severity in symptoms.items():
        if symptom in symptom_to_index:
            symptom_idx = symptom_to_index[symptom]
            # Set the feature value to the normalized severity
            features[symptom_idx] = float(severity) / 5.0  # Normalize severity to [0, 1]
    
    # Create a flat feature vector
    X_flat = features.reshape(1, -1)
    
    # Create a sequence for LSTM
    X_seq = prepare_sequence_data(X_flat, sequence_length)
    
    return (X_seq, X_flat)

def get_all_symptoms(feature_metadata):
    """
    Get a list of all symptoms for user selection
    
    Args:
        feature_metadata: Metadata about features
    
    Returns:
        list: All available symptoms
    """
    return feature_metadata['feature_names']