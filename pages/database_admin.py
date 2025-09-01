"""
Database administration page for the medication recommendation system.
This page allows initializing the database and viewing stored data.
"""

import streamlit as st
import pandas as pd
import sqlite3
import json
import os
import sys

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import database module
import database as db

# Set page config
st.set_page_config(
    page_title="Database Admin - Medication Recommendation System",
    page_icon="🗄️",
    layout="wide"
)

# Page header
st.title("🗄️ Database Administration")
st.markdown("""
This page allows you to manage the database for the medication recommendation system.
You can initialize the database, view stored data, and perform basic administrative tasks.
""")

# Sidebar
st.sidebar.header("Database Operations")

# Initialize database button
if st.sidebar.button("Initialize Database", type="primary"):
    with st.spinner("Initializing database..."):
        db.init_db()
        st.sidebar.success("Database initialized successfully!")

# Database status
st.sidebar.header("Database Status")
if os.path.exists(db.DB_PATH):
    st.sidebar.success(f"Database exists at {db.DB_PATH}")
    
    # Get database stats
    conn = db.get_db_connection()
    cursor = conn.cursor()
    
    # Count records in each table
    cursor.execute("SELECT COUNT(*) FROM users")
    users_count = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM health_records")
    health_records_count = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM recommendations")
    recommendations_count = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM feedback")
    feedback_count = cursor.fetchone()[0]
    
    conn.close()
    
    # Display stats
    st.sidebar.metric("Users", users_count)
    st.sidebar.metric("Health Records", health_records_count)
    st.sidebar.metric("Recommendations", recommendations_count)
    st.sidebar.metric("Feedback", feedback_count)
else:
    st.sidebar.warning("Database not found. Please initialize the database.")

# Main content - Tabs for different tables
tables_tab, analytics_tab = st.tabs(["Database Tables", "Analytics"])

with tables_tab:
    # Select table to view
    table = st.selectbox(
        "Select table to view",
        ["users", "health_records", "recommendations", "feedback"],
        index=0
    )
    
    if os.path.exists(db.DB_PATH):
        conn = db.get_db_connection()
        cursor = conn.cursor()
        
        # Get table data
        cursor.execute(f"SELECT * FROM {table} LIMIT 100")
        rows = cursor.fetchall()
        
        if rows:
            # Convert to dataframe for display
            df = pd.DataFrame([dict(row) for row in rows])
            
            # Special handling for JSON columns
            if table == 'health_records' and 'symptoms' in df.columns:
                df['symptoms'] = df['symptoms'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
                
            if table == 'recommendations':
                if 'medications' in df.columns:
                    df['medications'] = df['medications'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
                if 'precautions' in df.columns:
                    df['precautions'] = df['precautions'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
            
            # Display table
            st.dataframe(df)
            
            # Export option
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                "Download as CSV",
                csv,
                f"{table}.csv",
                "text/csv",
                key=f'download-{table}'
            )
        else:
            st.info(f"No data found in the {table} table.")
        
        conn.close()
    else:
        st.warning("Database not found. Please initialize the database.")

with analytics_tab:
    if os.path.exists(db.DB_PATH):
        # Only show analytics if we have data
        conn = db.get_db_connection()
        cursor = conn.cursor()
        
        # Quick check for data
        cursor.execute("SELECT COUNT(*) FROM recommendations")
        has_recommendations = cursor.fetchone()[0] > 0
        
        cursor.execute("SELECT COUNT(*) FROM health_records")
        has_health_records = cursor.fetchone()[0] > 0
        
        conn.close()
        
        if has_recommendations or has_health_records:
            col1, col2 = st.columns(2)
            
            with col1:
                if has_health_records:
                    st.subheader("Popular Symptoms")
                    popular_symptoms = db.get_popular_symptoms()
                    if not popular_symptoms.empty:
                        st.bar_chart(popular_symptoms.set_index('Symptom').head(15))
                    else:
                        st.info("No symptom data available yet.")
            
            with col2:
                if has_recommendations:
                    st.subheader("Disease Distribution")
                    disease_dist = db.get_disease_distribution()
                    if not disease_dist.empty:
                        st.bar_chart(disease_dist.set_index('disease').head(15))
                    else:
                        st.info("No disease data available yet.")
            
            if has_recommendations:
                st.subheader("Recommendation History")
                rec_history = db.get_recommendation_history()
                if not rec_history.empty:
                    st.line_chart(rec_history.set_index('date'))
                else:
                    st.info("No historical recommendation data available yet.")
        else:
            st.info("No data available for analytics. Start using the system to generate data.")
    else:
        st.warning("Database not found. Please initialize the database.")

# Footer
st.markdown("---")
st.markdown("Database Admin Tool for Medication Recommendation System")