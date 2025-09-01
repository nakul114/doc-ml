"""
User profile page for the medication recommendation system.
This page allows users to create and manage their profiles and view their consultation history.
"""

import streamlit as st
import pandas as pd
import json
import os
import sys
from datetime import datetime

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import database module
import database as db

# Set page config
st.set_page_config(
    page_title="User Profile - Medication Recommendation System",
    page_icon="👤",
    layout="wide"
)

# Initialize session state for user data
if 'user_id' not in st.session_state:
    st.session_state.user_id = None
if 'user_email' not in st.session_state:
    st.session_state.user_email = None
if 'user_name' not in st.session_state:
    st.session_state.user_name = None

# Page header
st.title("👤 User Profile")
st.markdown("""
Manage your profile and view your consultation history. Your health information
is stored securely in our database for future reference.
""")

# Sidebar - Login/Create Profile
st.sidebar.header("User Access")

# Check if database exists
if not os.path.exists(db.DB_PATH):
    st.sidebar.warning("Database not initialized. Please visit the Database Admin page to initialize.")
    db.init_db()  # Initialize database automatically
    st.sidebar.success("Database initialized!")

# Login/Signup tabs
login_tab, signup_tab = st.sidebar.tabs(["Login", "Create Profile"])

with login_tab:
    login_email = st.text_input("Email", key="login_email")
    login_button = st.button("Login", type="primary")
    
    if login_button:
        if login_email:
            user = db.get_user(email=login_email)
            if user:
                st.session_state.user_id = user['id']
                st.session_state.user_email = user['email']
                st.session_state.user_name = user['name']
                st.sidebar.success(f"Welcome back, {user['name']}!")
                st.rerun()
            else:
                st.sidebar.error("User not found. Please create a profile.")
        else:
            st.sidebar.error("Please enter your email.")

with signup_tab:
    signup_name = st.text_input("Name", key="signup_name")
    signup_email = st.text_input("Email", key="signup_email")
    signup_age = st.number_input("Age", min_value=1, max_value=120, value=30)
    signup_gender = st.selectbox("Gender", ["Male", "Female", "Other"])
    
    signup_button = st.button("Create Profile", type="primary")
    
    if signup_button:
        if signup_name and signup_email:
            # Check if user already exists
            existing_user = db.get_user(email=signup_email)
            if existing_user:
                st.sidebar.warning("User with this email already exists. Please login.")
            else:
                # Create new user
                user_id = db.add_user(signup_name, signup_age, signup_gender, signup_email)
                st.session_state.user_id = user_id
                st.session_state.user_email = signup_email
                st.session_state.user_name = signup_name
                st.sidebar.success("Profile created successfully!")
                st.rerun()
        else:
            st.sidebar.error("Please fill in all required fields.")

# Logout button
if st.session_state.user_id:
    st.sidebar.markdown("---")
    if st.sidebar.button("Logout"):
        st.session_state.user_id = None
        st.session_state.user_email = None
        st.session_state.user_name = None
        st.rerun()

# Main content - depends on login status
if st.session_state.user_id:
    # Get user details
    user = db.get_user(user_id=st.session_state.user_id)
    
    # User information box
    st.info(f"""
    **Logged in as:** {user['name']}  
    **Email:** {user['email']}  
    **Age:** {user['age']}  
    **Gender:** {user['gender']}  
    **Account Created:** {user['created_at']}
    """)
    
    # Consultation history
    st.header("Your Consultation History")
    
    # Get health records
    health_records = db.get_health_records(user_id=st.session_state.user_id)
    
    if health_records:
        for record in health_records:
            with st.expander(f"Consultation on {record['created_at']}", expanded=(health_records.index(record)==0)):
                # Display symptoms
                st.subheader("Symptoms Reported")
                symptoms_df = pd.DataFrame([
                    {"Symptom": symptom, "Severity": severity}
                    for symptom, severity in record['symptoms'].items()
                ])
                st.dataframe(symptoms_df)
                
                # Get recommendations for this health record
                recommendations = db.get_recommendations(health_record_id=record['id'])
                
                if recommendations:
                    st.subheader("Recommended Medications")
                    for i, rec in enumerate(recommendations):
                        st.markdown(f"**{i+1}. {rec['disease']}** (Confidence: {rec['confidence']:.2f})")
                        
                        # Medications
                        if rec['medications']:
                            st.markdown("**Medications:**")
                            for med in rec['medications']:
                                st.markdown(f"- {med}")
                        
                        # Precautions
                        if rec['precautions']:
                            st.markdown("**Precautions:**")
                            for prec in rec['precautions']:
                                st.markdown(f"- {prec}")
                        
                        # Feedback option
                        feedback = db.get_feedback(recommendation_id=rec['id'])
                        
                        if feedback:
                            # Display existing feedback
                            st.markdown(f"**Your rating:** {'⭐' * feedback[0]['rating']}")
                            if feedback[0]['comments']:
                                st.markdown(f"**Comments:** {feedback[0]['comments']}")
                        else:
                            # Feedback form
                            with st.form(key=f"feedback_form_{rec['id']}"):
                                st.markdown("**How helpful was this recommendation?**")
                                rating = st.slider("Rating", 1, 5, 3, key=f"rating_{rec['id']}")
                                comments = st.text_area("Comments (optional)", key=f"comments_{rec['id']}")
                                
                                submit_button = st.form_submit_button("Submit Feedback")
                                if submit_button:
                                    db.add_feedback(rec['id'], rating, comments)
                                    st.success("Feedback submitted!")
                                    st.rerun()
                        
                        st.markdown("---")
                else:
                    st.info("No medication recommendations for this consultation.")
    else:
        st.info("You don't have any consultations yet. Go to the Medication Recommendation page to get started.")

else:
    # Not logged in - show information about profiles
    st.warning("Please login or create a profile to access your personalized health information.")
    
    st.markdown("""
    ### Benefits of Creating a Profile:
    
    - Save your consultation history for future reference
    - Track your symptoms and medication recommendations over time
    - Provide feedback on medication recommendations to help improve the system
    - Receive more personalized recommendations based on your health history
    
    Use the sidebar to login or create a new profile.
    """)

# Footer
st.markdown("---")
st.markdown("User Profile Management for Medication Recommendation System")