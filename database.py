"""
Database module for the medication recommendation system.
Uses SQLite to store user profiles, health records, and recommendation history.
"""

import sqlite3
import os
import json
import pandas as pd
from datetime import datetime

# Define the database file path
DB_PATH = 'data/medrecsys.db'

def ensure_db_directory():
    """Ensure the database directory exists."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

def get_db_connection():
    """
    Create a database connection to the SQLite database
    Returns: Connection object
    """
    ensure_db_directory()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # Return rows as dictionaries
    return conn

def init_db():
    """
    Initialize the database schema if it doesn't exist.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create users table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        age INTEGER,
        gender TEXT,
        email TEXT UNIQUE,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    ''')
    
    # Create health_records table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS health_records (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        symptoms TEXT, -- JSON string of symptoms with severity
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users (id)
    )
    ''')
    
    # Create recommendations table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS recommendations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        health_record_id INTEGER,
        disease TEXT,
        confidence REAL,
        medications TEXT, -- JSON string of medications
        precautions TEXT, -- JSON string of precautions
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (health_record_id) REFERENCES health_records (id)
    )
    ''')
    
    # Create feedback table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        recommendation_id INTEGER,
        rating INTEGER, -- 1-5 star rating
        comments TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (recommendation_id) REFERENCES recommendations (id)
    )
    ''')
    
    conn.commit()
    conn.close()
    
    print("Database initialized successfully")

# User Management Functions

def add_user(name, age, gender, email):
    """
    Add a new user to the database
    
    Args:
        name: User's name
        age: User's age
        gender: User's gender
        email: User's email (unique)
        
    Returns:
        user_id: ID of the newly created user
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute(
            "INSERT INTO users (name, age, gender, email) VALUES (?, ?, ?, ?)",
            (name, age, gender, email)
        )
        conn.commit()
        user_id = cursor.lastrowid
    except sqlite3.IntegrityError:
        # Email already exists
        cursor.execute("SELECT id FROM users WHERE email = ?", (email,))
        user_id = cursor.fetchone()['id']
    finally:
        conn.close()
    
    return user_id

def get_user(user_id=None, email=None):
    """
    Get user by ID or email
    
    Args:
        user_id: User ID (optional)
        email: User email (optional)
        
    Returns:
        User data as dictionary
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    if user_id:
        cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
    elif email:
        cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
    else:
        conn.close()
        return None
    
    user = cursor.fetchone()
    conn.close()
    
    return dict(user) if user else None

def get_all_users():
    """
    Get all users from the database
    
    Returns:
        List of user dictionaries
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT * FROM users ORDER BY created_at DESC")
    users = [dict(row) for row in cursor.fetchall()]
    
    conn.close()
    return users

# Health Record Functions

def add_health_record(user_id, symptoms_dict):
    """
    Add a new health record for a user
    
    Args:
        user_id: User ID
        symptoms_dict: Dictionary mapping symptoms to severity values
        
    Returns:
        health_record_id: ID of the newly created health record
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Convert dict to JSON string
    symptoms_json = json.dumps(symptoms_dict)
    
    cursor.execute(
        "INSERT INTO health_records (user_id, symptoms) VALUES (?, ?)",
        (user_id, symptoms_json)
    )
    
    health_record_id = cursor.lastrowid
    conn.commit()
    conn.close()
    
    return health_record_id

def get_health_records(user_id=None, limit=10):
    """
    Get health records for a user
    
    Args:
        user_id: User ID (optional, if None returns all records)
        limit: Maximum number of records to return
        
    Returns:
        List of health record dictionaries
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    if user_id:
        cursor.execute(
            "SELECT * FROM health_records WHERE user_id = ? ORDER BY created_at DESC LIMIT ?", 
            (user_id, limit)
        )
    else:
        cursor.execute(
            "SELECT * FROM health_records ORDER BY created_at DESC LIMIT ?", 
            (limit,)
        )
    
    records = []
    for row in cursor.fetchall():
        record = dict(row)
        record['symptoms'] = json.loads(record['symptoms'])
        records.append(record)
    
    conn.close()
    return records

# Recommendation Functions

def add_recommendation(health_record_id, disease, confidence, medications, precautions):
    """
    Add a new recommendation for a health record
    
    Args:
        health_record_id: Health record ID
        disease: Predicted disease
        confidence: Confidence score
        medications: List of medications
        precautions: List of precautions
        
    Returns:
        recommendation_id: ID of the newly created recommendation
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Convert lists to JSON strings
    medications_json = json.dumps(medications)
    precautions_json = json.dumps(precautions)
    
    cursor.execute(
        "INSERT INTO recommendations (health_record_id, disease, confidence, medications, precautions) VALUES (?, ?, ?, ?, ?)",
        (health_record_id, disease, confidence, medications_json, precautions_json)
    )
    
    recommendation_id = cursor.lastrowid
    conn.commit()
    conn.close()
    
    return recommendation_id

def get_recommendations(health_record_id=None, user_id=None, limit=10):
    """
    Get recommendations for a health record or user
    
    Args:
        health_record_id: Health record ID (optional)
        user_id: User ID (optional)
        limit: Maximum number of recommendations to return
        
    Returns:
        List of recommendation dictionaries
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    if health_record_id:
        cursor.execute(
            "SELECT * FROM recommendations WHERE health_record_id = ? ORDER BY created_at DESC LIMIT ?", 
            (health_record_id, limit)
        )
    elif user_id:
        cursor.execute(
            """
            SELECT r.* 
            FROM recommendations r
            JOIN health_records h ON r.health_record_id = h.id
            WHERE h.user_id = ?
            ORDER BY r.created_at DESC LIMIT ?
            """, 
            (user_id, limit)
        )
    else:
        cursor.execute(
            "SELECT * FROM recommendations ORDER BY created_at DESC LIMIT ?", 
            (limit,)
        )
    
    recommendations = []
    for row in cursor.fetchall():
        rec = dict(row)
        rec['medications'] = json.loads(rec['medications'])
        rec['precautions'] = json.loads(rec['precautions'])
        recommendations.append(rec)
    
    conn.close()
    return recommendations

# Feedback Functions

def add_feedback(recommendation_id, rating, comments=""):
    """
    Add feedback for a recommendation
    
    Args:
        recommendation_id: Recommendation ID
        rating: Rating (1-5)
        comments: Additional comments
        
    Returns:
        feedback_id: ID of the newly created feedback
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute(
        "INSERT INTO feedback (recommendation_id, rating, comments) VALUES (?, ?, ?)",
        (recommendation_id, rating, comments)
    )
    
    feedback_id = cursor.lastrowid
    conn.commit()
    conn.close()
    
    return feedback_id

def get_feedback(recommendation_id=None):
    """
    Get feedback for a recommendation
    
    Args:
        recommendation_id: Recommendation ID (optional, if None returns all feedback)
        
    Returns:
        List of feedback dictionaries
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    if recommendation_id:
        cursor.execute(
            "SELECT * FROM feedback WHERE recommendation_id = ? ORDER BY created_at DESC", 
            (recommendation_id,)
        )
    else:
        cursor.execute("SELECT * FROM feedback ORDER BY created_at DESC")
    
    feedback = [dict(row) for row in cursor.fetchall()]
    conn.close()
    
    return feedback

# Analytics Functions

def get_popular_symptoms():
    """
    Get the most frequently reported symptoms
    
    Returns:
        DataFrame with symptoms and their frequencies
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT symptoms FROM health_records")
    all_symptoms = cursor.fetchall()
    conn.close()
    
    # Parse all symptoms and count frequencies
    symptom_counts = {}
    for record in all_symptoms:
        symptoms_dict = json.loads(record['symptoms'])
        for symptom, severity in symptoms_dict.items():
            if symptom in symptom_counts:
                symptom_counts[symptom] += 1
            else:
                symptom_counts[symptom] = 1
    
    # Convert to DataFrame
    df = pd.DataFrame({
        'Symptom': list(symptom_counts.keys()),
        'Frequency': list(symptom_counts.values())
    })
    
    return df.sort_values('Frequency', ascending=False)

def get_disease_distribution():
    """
    Get the distribution of diseases from recommendations
    
    Returns:
        DataFrame with diseases and their frequencies
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT disease, COUNT(*) as count FROM recommendations GROUP BY disease ORDER BY count DESC")
    diseases = cursor.fetchall()
    conn.close()
    
    return pd.DataFrame([dict(row) for row in diseases])

def get_recommendation_history(days=30):
    """
    Get the recommendation history for the last N days
    
    Args:
        days: Number of days to look back
        
    Returns:
        DataFrame with date and count of recommendations
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute(
        f"""
        SELECT DATE(created_at) as date, COUNT(*) as count 
        FROM recommendations 
        WHERE created_at >= date('now', '-{days} days')
        GROUP BY DATE(created_at)
        ORDER BY date
        """
    )
    history = cursor.fetchall()
    conn.close()
    
    return pd.DataFrame([dict(row) for row in history])

# Initialize the database
if __name__ == "__main__":
    init_db()