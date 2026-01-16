import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json

# Page configuration
st.set_page_config(
    page_title="Fitness Tracker & Calorie Predictor",
    page_icon="💪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-weight: 600;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #764ba2 0%, #667eea 100%);
    }
    .success-box {
        padding: 1rem;
        border-radius: 5px;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# File paths for data persistence
DATA_DIR = "user_data"
PROFILES_FILE = os.path.join(DATA_DIR, "user_profiles.json")
ACTIVITIES_FILE = os.path.join(DATA_DIR, "activities.csv")
VITALS_FILE = os.path.join(DATA_DIR, "vitals.csv")
GOALS_FILE = os.path.join(DATA_DIR, "goals.json")

# Create data directory if it doesn't exist
os.makedirs(DATA_DIR, exist_ok=True)

# Initialize session state
if 'current_user' not in st.session_state:
    st.session_state.current_user = None
if 'user_profiles' not in st.session_state:
    st.session_state.user_profiles = {}

# Load model
@st.cache_resource
def load_model():
    try:
        with open('calorie_model.pkl', 'rb') as f:
            model = pickle.load(f)
        return model
    except FileNotFoundError:
        st.error("Model file 'calorie_model.pkl' not found!")
        st.stop()
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.stop()

model = load_model()

# Data persistence functions
def load_profiles():
    if os.path.exists(PROFILES_FILE):
        try:
            with open(PROFILES_FILE, 'r') as f:
                return json.load(f)
        except:
            return {}
    return {}

def save_profiles(profiles):
    with open(PROFILES_FILE, 'w') as f:
        json.dump(profiles, f, indent=2)

def load_activities():
    if os.path.exists(ACTIVITIES_FILE):
        try:
            return pd.read_csv(ACTIVITIES_FILE)
        except:
            return pd.DataFrame(columns=['user_id', 'timestamp', 'gender', 'age', 'height', 'weight', 
                                        'duration', 'heart_rate', 'body_temp', 'calories_predicted'])
    return pd.DataFrame(columns=['user_id', 'timestamp', 'gender', 'age', 'height', 'weight', 
                                'duration', 'heart_rate', 'body_temp', 'calories_predicted'])

def save_activity(activity_data):
    df = load_activities()
    new_row = pd.DataFrame([activity_data])
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(ACTIVITIES_FILE, index=False)

def load_vitals():
    if os.path.exists(VITALS_FILE):
        try:
            return pd.read_csv(VITALS_FILE)
        except:
            return pd.DataFrame(columns=['user_id', 'timestamp', 'heart_rate', 'body_temp', 
                                        'weight', 'blood_pressure_sys', 'blood_pressure_dia', 'notes'])
    return pd.DataFrame(columns=['user_id', 'timestamp', 'heart_rate', 'body_temp', 
                                'weight', 'blood_pressure_sys', 'blood_pressure_dia', 'notes'])

def save_vitals(vitals_data):
    df = load_vitals()
    new_row = pd.DataFrame([vitals_data])
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(VITALS_FILE, index=False)

def load_goals():
    if os.path.exists(GOALS_FILE):
        try:
            with open(GOALS_FILE, 'r') as f:
                return json.load(f)
        except:
            return {}
    return {}

def save_goals(goals):
    with open(GOALS_FILE, 'w') as f:
        json.dump(goals, f, indent=2)

# Utility functions
def calculate_bmi(weight, height):
    """Calculate BMI (Body Mass Index)"""
    height_m = height / 100  # Convert cm to meters
    return weight / (height_m ** 2)

def get_bmi_category(bmi):
    """Get BMI category"""
    if bmi < 18.5:
        return "Underweight", "🔵"
    elif bmi < 25:
        return "Normal", "🟢"
    elif bmi < 30:
        return "Overweight", "🟡"
    else:
        return "Obese", "🔴"

def predict_calories(gender, age, height, weight, duration, heart_rate, body_temp):
    """Predict calories using the trained model"""
    try:
        # Gender encoding: 0 = Male, 1 = Female
        gender_encoded = 0 if gender.lower() == 'male' else 1
        
        input_data = np.array([[gender_encoded, age, height, weight, duration, heart_rate, body_temp]])
        prediction = model.predict(input_data)[0]
        return max(0, round(prediction, 2))  # Ensure non-negative
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return None

def get_activity_intensity(calories, duration):
    """Determine activity intensity based on calories per minute"""
    if duration == 0:
        return "N/A"
    cpm = calories / duration
    if cpm < 5:
        return "Light"
    elif cpm < 10:
        return "Moderate"
    elif cpm < 15:
        return "Vigorous"
    else:
        return "Very Vigorous"

# Sidebar - User Profile
with st.sidebar:
    st.markdown("## 👤 User Profile")
    
    # Load profiles
    profiles = load_profiles()
    
    # User selection/creation
    user_names = list(profiles.keys())
    if user_names:
        selected_user = st.selectbox("Select User", ["New User"] + user_names)
    else:
        selected_user = "New User"
    
    if selected_user == "New User":
        st.markdown("### Create New Profile")
        new_name = st.text_input("Name", key="new_name")
        new_gender = st.selectbox("Gender", ["Male", "Female"], key="new_gender")
        new_age = st.number_input("Age", min_value=1, max_value=120, value=30, key="new_age")
        new_height = st.number_input("Height (cm)", min_value=50, max_value=250, value=170, key="new_height")
        new_weight = st.number_input("Weight (kg)", min_value=20, max_value=300, value=70, key="new_weight")
        
        if st.button("Create Profile"):
            if new_name and new_name not in profiles:
                profiles[new_name] = {
                    "gender": new_gender,
                    "age": int(new_age),
                    "height": float(new_height),
                    "weight": float(new_weight),
                    "created_at": datetime.now().isoformat()
                }
                save_profiles(profiles)
                st.success(f"Profile '{new_name}' created!")
                st.rerun()
            elif new_name in profiles:
                st.error("User already exists!")
    
    else:
        st.session_state.current_user = selected_user
        user_data = profiles[selected_user]
        
        st.markdown(f"### {selected_user}")
        st.write(f"**Gender:** {user_data['gender']}")
        st.write(f"**Age:** {user_data['age']} years")
        st.write(f"**Height:** {user_data['height']} cm")
        st.write(f"**Weight:** {user_data['weight']} kg")
        
        # Calculate and display BMI
        bmi = calculate_bmi(user_data['weight'], user_data['height'])
        bmi_category, bmi_emoji = get_bmi_category(bmi)
        st.markdown(f"**BMI:** {bmi:.1f} {bmi_emoji} ({bmi_category})")
        
        # Update profile
        with st.expander("Update Profile"):
            updated_weight = st.number_input("Weight (kg)", value=float(user_data['weight']), 
                                           min_value=20.0, max_value=300.0, key="update_weight")
            if st.button("Update Weight"):
                profiles[selected_user]['weight'] = float(updated_weight)
                save_profiles(profiles)
                st.success("Weight updated!")
                st.rerun()

# Main content
st.markdown('<h1 class="main-header">💪 Fitness Tracker & Calorie Predictor</h1>', unsafe_allow_html=True)

# Navigation tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["🏠 Home", "🔥 Calorie Predictor", "📊 Activity History", 
                                              "❤️ Vitals Tracker", "📈 Analytics", "🎯 Goals & Insights"])

# Tab 1: Home Dashboard
with tab1:
    if st.session_state.current_user:
        user_data = profiles[st.session_state.current_user]
        
        st.markdown("## Welcome to Your Fitness Dashboard!")
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        # Load user activities
        activities_df = load_activities()
        user_activities = activities_df[activities_df['user_id'] == st.session_state.current_user] if not activities_df.empty else pd.DataFrame()
        
        # Calculate statistics
        total_calories = user_activities['calories_predicted'].sum() if not user_activities.empty else 0
        total_activities = len(user_activities)
        avg_calories = user_activities['calories_predicted'].mean() if not user_activities.empty else 0
        total_duration = user_activities['duration'].sum() if not user_activities.empty else 0
        
        with col1:
            st.metric("Total Calories Burned", f"{total_calories:.0f}", "🔥")
        with col2:
            st.metric("Total Activities", f"{total_activities}", "📝")
        with col3:
            st.metric("Avg Calories/Activity", f"{avg_calories:.1f}", "📊")
        with col4:
            st.metric("Total Exercise Time", f"{total_duration:.0f} min", "⏱️")
        
        # Recent activities
        st.markdown("### Recent Activities")
        if not user_activities.empty:
            recent = user_activities.sort_values('timestamp', ascending=False).head(5)
            st.dataframe(recent[['timestamp', 'duration', 'heart_rate', 'calories_predicted']], 
                        use_container_width=True, hide_index=True)
        else:
            st.info("No activities recorded yet. Start tracking your workouts!")
        
        # Health summary
        st.markdown("### Health Summary")
        col1, col2 = st.columns(2)
        
        with col1:
            bmi = calculate_bmi(user_data['weight'], user_data['height'])
            bmi_category, bmi_emoji = get_bmi_category(bmi)
            st.markdown(f"""
            <div class="metric-card">
                <h3>BMI: {bmi:.1f}</h3>
                <p>{bmi_category} {bmi_emoji}</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            # Load vitals
            vitals_df = load_vitals()
            user_vitals = vitals_df[vitals_df['user_id'] == st.session_state.current_user] if not vitals_df.empty else pd.DataFrame()
            
            if not user_vitals.empty:
                latest_vitals = user_vitals.sort_values('timestamp', ascending=False).iloc[0]
                avg_hr = user_vitals['heart_rate'].mean()
                st.markdown(f"""
                <div class="metric-card">
                    <h3>Avg Heart Rate</h3>
                    <p>{avg_hr:.0f} bpm</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.info("Log your vitals to see health insights!")
    else:
        st.info("👈 Please create or select a user profile from the sidebar to get started!")

# Tab 2: Calorie Predictor
with tab2:
    st.markdown("## 🔥 Calorie Burn Predictor")
    
    if st.session_state.current_user:
        user_data = profiles[st.session_state.current_user]
        
        st.markdown("### Enter Your Exercise Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Pre-fill with user data
            gender = st.selectbox("Gender", ["Male", "Female"], 
                                index=0 if user_data['gender'] == "Male" else 1)
            age = st.number_input("Age", min_value=1, max_value=120, 
                                value=user_data['age'])
            height = st.number_input("Height (cm)", min_value=50.0, max_value=250.0, 
                                   value=float(user_data['height']))
            weight = st.number_input("Weight (kg)", min_value=20.0, max_value=300.0, 
                                   value=float(user_data['weight']))
        
        with col2:
            duration = st.number_input("Exercise Duration (minutes)", min_value=0.1, 
                                     max_value=600.0, value=30.0, step=0.5)
            heart_rate = st.number_input("Heart Rate (bpm)", min_value=40, 
                                        max_value=220, value=100)
            body_temp = st.number_input("Body Temperature (°C)", min_value=35.0, 
                                       max_value=42.0, value=38.5, step=0.1)
        
        # Prediction button
        if st.button("🔥 Predict Calories", use_container_width=True):
            with st.spinner("Calculating calories..."):
                calories = predict_calories(gender, age, height, weight, duration, 
                                          heart_rate, body_temp)
                
                if calories is not None:
                    # Display result
                    st.markdown("---")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Predicted Calories", f"{calories:.1f}", "🔥")
                    
                    intensity = get_activity_intensity(calories, duration)
                    with col2:
                        st.metric("Activity Intensity", intensity, "⚡")
                    
                    cpm = calories / duration if duration > 0 else 0
                    with col3:
                        st.metric("Calories/Minute", f"{cpm:.2f}", "📈")
                    
                    # Activity classification
                    if calories < 100:
                        classification = "Light Activity"
                        emoji = "🟢"
                    elif calories < 300:
                        classification = "Moderate Activity"
                        emoji = "🟡"
                    elif calories < 500:
                        classification = "Vigorous Activity"
                        emoji = "🟠"
                    else:
                        classification = "Very Intense Activity"
                        emoji = "🔴"
                    
                    st.markdown(f"""
                    <div class="success-box">
                        <h3>{emoji} {classification}</h3>
                        <p>Great job! Keep up the excellent work!</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Save activity option
                    if st.button("💾 Save This Activity"):
                        activity_data = {
                            'user_id': st.session_state.current_user,
                            'timestamp': datetime.now().isoformat(),
                            'gender': gender,
                            'age': int(age),
                            'height': float(height),
                            'weight': float(weight),
                            'duration': float(duration),
                            'heart_rate': float(heart_rate),
                            'body_temp': float(body_temp),
                            'calories_predicted': float(calories)
                        }
                        save_activity(activity_data)
                        st.success("Activity saved successfully! 🎉")
                        st.rerun()
    else:
        st.warning("Please create or select a user profile from the sidebar first!")

# Tab 3: Activity History
with tab3:
    st.markdown("## 📊 Activity History")
    
    if st.session_state.current_user:
        activities_df = load_activities()
        user_activities = activities_df[activities_df['user_id'] == st.session_state.current_user] if not activities_df.empty else pd.DataFrame()
        
        if not user_activities.empty:
            # Convert timestamp to datetime
            user_activities['timestamp'] = pd.to_datetime(user_activities['timestamp'])
            user_activities = user_activities.sort_values('timestamp', ascending=False)
            
            # Filters
            col1, col2 = st.columns(2)
            with col1:
                date_range = st.selectbox("Time Period", 
                                        ["All Time", "Last 7 Days", "Last 30 Days", "Last 90 Days"])
            with col2:
                sort_by = st.selectbox("Sort By", 
                                      ["Date (Newest)", "Date (Oldest)", "Calories (High)", "Calories (Low)"])
            
            # Filter by date
            if date_range != "All Time":
                days = {"Last 7 Days": 7, "Last 30 Days": 30, "Last 90 Days": 90}[date_range]
                cutoff_date = datetime.now() - timedelta(days=days)
                user_activities = user_activities[user_activities['timestamp'] >= cutoff_date]
            
            # Sort
            if sort_by == "Date (Newest)":
                user_activities = user_activities.sort_values('timestamp', ascending=False)
            elif sort_by == "Date (Oldest)":
                user_activities = user_activities.sort_values('timestamp', ascending=True)
            elif sort_by == "Calories (High)":
                user_activities = user_activities.sort_values('calories_predicted', ascending=False)
            else:
                user_activities = user_activities.sort_values('calories_predicted', ascending=True)
            
            # Display table
            display_cols = ['timestamp', 'duration', 'heart_rate', 'body_temp', 'calories_predicted']
            st.dataframe(user_activities[display_cols], use_container_width=True, hide_index=True)
            
            # Statistics
            st.markdown("### Statistics")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Activities", len(user_activities))
            with col2:
                st.metric("Total Calories", f"{user_activities['calories_predicted'].sum():.0f}")
            with col3:
                st.metric("Avg Calories", f"{user_activities['calories_predicted'].mean():.1f}")
            with col4:
                st.metric("Total Duration", f"{user_activities['duration'].sum():.0f} min")
        else:
            st.info("No activities recorded yet. Start predicting calories to build your history!")
    else:
        st.warning("Please create or select a user profile from the sidebar first!")

# Tab 4: Vitals Tracker
with tab4:
    st.markdown("## ❤️ Vitals Tracker")
    
    if st.session_state.current_user:
        user_data = profiles[st.session_state.current_user]
        
        st.markdown("### Log Your Vitals")
        
        col1, col2 = st.columns(2)
        
        with col1:
            heart_rate = st.number_input("Heart Rate (bpm)", min_value=40, max_value=220, 
                                       value=75, key="vitals_hr")
            body_temp = st.number_input("Body Temperature (°C)", min_value=35.0, max_value=42.0, 
                                      value=37.0, step=0.1, key="vitals_temp")
            weight = st.number_input("Weight (kg)", min_value=20.0, max_value=300.0, 
                                   value=float(user_data['weight']), key="vitals_weight")
        
        with col2:
            bp_sys = st.number_input("Blood Pressure - Systolic", min_value=80, max_value=200, 
                                    value=120, key="vitals_bp_sys")
            bp_dia = st.number_input("Blood Pressure - Diastolic", min_value=40, max_value=150, 
                                    value=80, key="vitals_bp_dia")
            notes = st.text_area("Notes (optional)", key="vitals_notes", height=100)
        
        if st.button("💾 Save Vitals", use_container_width=True):
            vitals_data = {
                'user_id': st.session_state.current_user,
                'timestamp': datetime.now().isoformat(),
                'heart_rate': float(heart_rate),
                'body_temp': float(body_temp),
                'weight': float(weight),
                'blood_pressure_sys': int(bp_sys),
                'blood_pressure_dia': int(bp_dia),
                'notes': notes
            }
            save_vitals(vitals_data)
            
            # Update profile weight if changed
            if weight != user_data['weight']:
                profiles[st.session_state.current_user]['weight'] = float(weight)
                save_profiles(profiles)
            
            st.success("Vitals saved successfully! 🎉")
            st.rerun()
        
        st.markdown("---")
        st.markdown("### Vitals History")
        
        vitals_df = load_vitals()
        user_vitals = vitals_df[vitals_df['user_id'] == st.session_state.current_user] if not vitals_df.empty else pd.DataFrame()
        
        if not user_vitals.empty:
            user_vitals['timestamp'] = pd.to_datetime(user_vitals['timestamp'])
            user_vitals = user_vitals.sort_values('timestamp', ascending=False)
            
            # Display table
            display_cols = ['timestamp', 'heart_rate', 'body_temp', 'weight', 
                          'blood_pressure_sys', 'blood_pressure_dia', 'notes']
            st.dataframe(user_vitals[display_cols], use_container_width=True, hide_index=True)
            
            # Health insights
            st.markdown("### Health Insights")
            col1, col2, col3 = st.columns(3)
            
            avg_hr = user_vitals['heart_rate'].mean()
            avg_temp = user_vitals['body_temp'].mean()
            latest_weight = user_vitals['weight'].iloc[0]
            prev_weight = user_vitals['weight'].iloc[-1] if len(user_vitals) > 1 else latest_weight
            
            with col1:
                hr_status = "Normal" if 60 <= avg_hr <= 100 else "Check with doctor"
                st.metric("Avg Heart Rate", f"{avg_hr:.0f} bpm", hr_status)
            
            with col2:
                temp_status = "Normal" if 36.1 <= avg_temp <= 37.2 else "Check with doctor"
                st.metric("Avg Body Temp", f"{avg_temp:.1f} °C", temp_status)
            
            with col3:
                weight_change = latest_weight - prev_weight
                st.metric("Weight Change", f"{weight_change:+.1f} kg", 
                         f"{'Gain' if weight_change > 0 else 'Loss' if weight_change < 0 else 'Stable'}")
        else:
            st.info("No vitals recorded yet. Start logging to track your health!")
    else:
        st.warning("Please create or select a user profile from the sidebar first!")

# Tab 5: Analytics
with tab5:
    st.markdown("## 📈 Analytics & Insights")
    
    if st.session_state.current_user:
        activities_df = load_activities()
        vitals_df = load_vitals()
        
        user_activities = activities_df[activities_df['user_id'] == st.session_state.current_user] if not activities_df.empty else pd.DataFrame()
        user_vitals = vitals_df[vitals_df['user_id'] == st.session_state.current_user] if not vitals_df.empty else pd.DataFrame()
        
        if not user_activities.empty:
            user_activities['timestamp'] = pd.to_datetime(user_activities['timestamp'])
            
            # Calorie trends
            st.markdown("### Calorie Burn Trends")
            daily_calories = user_activities.groupby(user_activities['timestamp'].dt.date)['calories_predicted'].sum().reset_index()
            daily_calories.columns = ['Date', 'Calories']
            
            fig = px.line(daily_calories, x='Date', y='Calories', 
                         title='Daily Calories Burned Over Time',
                         markers=True)
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Activity intensity distribution
            col1, col2 = st.columns(2)
            
            with col1:
                user_activities['intensity'] = user_activities.apply(
                    lambda x: get_activity_intensity(x['calories_predicted'], x['duration']), axis=1
                )
                intensity_counts = user_activities['intensity'].value_counts()
                
                fig = px.pie(values=intensity_counts.values, names=intensity_counts.index,
                           title='Activity Intensity Distribution')
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Duration vs Calories
                fig = px.scatter(user_activities, x='duration', y='calories_predicted',
                               size='heart_rate', color='body_temp',
                               title='Duration vs Calories (Size=Heart Rate, Color=Body Temp)',
                               labels={'duration': 'Duration (min)', 'calories_predicted': 'Calories'})
                st.plotly_chart(fig, use_container_width=True)
            
            # Weekly summary
            st.markdown("### Weekly Summary")
            user_activities['week'] = user_activities['timestamp'].dt.to_period('W')
            weekly_summary = user_activities.groupby('week').agg({
                'calories_predicted': 'sum',
                'duration': 'sum',
                'timestamp': 'count'
            }).reset_index()
            weekly_summary.columns = ['Week', 'Total Calories', 'Total Duration (min)', 'Activity Count']
            weekly_summary['Week'] = weekly_summary['Week'].astype(str)
            
            st.dataframe(weekly_summary, use_container_width=True, hide_index=True)
        
        if not user_vitals.empty:
            user_vitals['timestamp'] = pd.to_datetime(user_vitals['timestamp'])
            
            st.markdown("### Vitals Trends")
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.line(user_vitals, x='timestamp', y='heart_rate',
                             title='Heart Rate Over Time')
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = px.line(user_vitals, x='timestamp', y='weight',
                             title='Weight Trend Over Time')
                st.plotly_chart(fig, use_container_width=True)
        
        if user_activities.empty and user_vitals.empty:
            st.info("Start logging activities and vitals to see analytics!")
    else:
        st.warning("Please create or select a user profile from the sidebar first!")

# Tab 6: Goals & Insights
with tab6:
    st.markdown("## 🎯 Goals & Insights")
    
    if st.session_state.current_user:
        goals = load_goals()
        user_goals = goals.get(st.session_state.current_user, {})
        
        # Goal setting
        st.markdown("### Set Your Goals")
        
        col1, col2 = st.columns(2)
        
        with col1:
            daily_calorie_goal = st.number_input("Daily Calorie Burn Goal", min_value=0, 
                                                value=user_goals.get('daily_calories', 500), 
                                                key="goal_calories")
            weekly_activity_goal = st.number_input("Weekly Activity Goal (sessions)", min_value=0, 
                                                 value=user_goals.get('weekly_activities', 5), 
                                                 key="goal_activities")
        
        with col2:
            target_weight = st.number_input("Target Weight (kg)", min_value=20.0, max_value=300.0, 
                                          value=user_goals.get('target_weight', 
                                          float(profiles[st.session_state.current_user]['weight'])), 
                                          key="goal_weight")
            if user_goals.get('target_date'):
                try:
                    target_date_value = datetime.fromisoformat(user_goals['target_date']).date()
                except:
                    target_date_value = datetime.now().date() + timedelta(days=90)
            else:
                target_date_value = datetime.now().date() + timedelta(days=90)
            
            target_date = st.date_input("Target Date", value=target_date_value, key="goal_date")
        
        if st.button("💾 Save Goals", use_container_width=True):
            goals[st.session_state.current_user] = {
                'daily_calories': int(daily_calorie_goal),
                'weekly_activities': int(weekly_activity_goal),
                'target_weight': float(target_weight),
                'target_date': target_date.isoformat()
            }
            save_goals(goals)
            st.success("Goals saved successfully! 🎉")
            st.rerun()
        
        st.markdown("---")
        st.markdown("### Progress Tracking")
        
        # Load activities for progress
        activities_df = load_activities()
        user_activities = activities_df[activities_df['user_id'] == st.session_state.current_user] if not activities_df.empty else pd.DataFrame()
        
        if not user_activities.empty:
            user_activities['timestamp'] = pd.to_datetime(user_activities['timestamp'])
            today = datetime.now().date()
            
            # Daily progress
            today_activities = user_activities[user_activities['timestamp'].dt.date == today]
            today_calories = today_activities['calories_predicted'].sum()
            daily_progress = (today_calories / daily_calorie_goal * 100) if daily_calorie_goal > 0 else 0
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Today's Calories", f"{today_calories:.0f}", 
                         f"{daily_progress:.1f}% of goal")
                st.progress(min(daily_progress / 100, 1.0))
            
            # Weekly progress
            week_start = today - timedelta(days=today.weekday())
            week_activities = user_activities[user_activities['timestamp'].dt.date >= week_start]
            weekly_count = len(week_activities)
            weekly_progress = (weekly_count / weekly_activity_goal * 100) if weekly_activity_goal > 0 else 0
            
            with col2:
                st.metric("This Week's Activities", weekly_count, 
                         f"{weekly_progress:.1f}% of goal")
                st.progress(min(weekly_progress / 100, 1.0))
            
            # Weight goal progress
            vitals_df = load_vitals()
            user_vitals = vitals_df[vitals_df['user_id'] == st.session_state.current_user] if not vitals_df.empty else pd.DataFrame()
            
            if not user_vitals.empty:
                current_weight = user_vitals['weight'].iloc[0]
                start_weight = profiles[st.session_state.current_user].get('start_weight', current_weight)
                weight_to_lose = start_weight - target_weight
                weight_lost = start_weight - current_weight
                
                if weight_to_lose != 0:
                    weight_progress = (weight_lost / weight_to_lose * 100) if weight_to_lose > 0 else 0
                    st.metric("Weight Progress", f"{current_weight:.1f} kg", 
                             f"{weight_lost:+.1f} kg ({weight_progress:.1f}% to goal)")
                    st.progress(min(max(weight_progress / 100, 0), 1.0))
        
        # Health insights
        st.markdown("---")
        st.markdown("### 💡 Health Insights")
        
        insights = []
        
        if not user_activities.empty:
            # Activity frequency
            days_active = user_activities['timestamp'].dt.date.nunique()
            total_days = (datetime.now().date() - user_activities['timestamp'].dt.date.min()).days + 1
            consistency = (days_active / total_days * 100) if total_days > 0 else 0
            
            if consistency >= 70:
                insights.append("✅ Excellent activity consistency! You're maintaining a regular exercise routine.")
            elif consistency >= 50:
                insights.append("💪 Good activity consistency. Try to exercise more regularly for better results.")
            else:
                insights.append("📅 Consider increasing your activity frequency for better health outcomes.")
            
            # Calorie trends
            if len(user_activities) >= 7:
                recent_avg = user_activities.head(7)['calories_predicted'].mean()
                older_avg = user_activities.tail(7)['calories_predicted'].mean() if len(user_activities) >= 14 else recent_avg
                
                if recent_avg > older_avg * 1.1:
                    insights.append("📈 Great progress! Your recent calorie burn is significantly higher than before.")
                elif recent_avg < older_avg * 0.9:
                    insights.append("📉 Your calorie burn has decreased. Consider increasing workout intensity.")
            
            # Heart rate analysis
            avg_hr = user_activities['heart_rate'].mean()
            if avg_hr > 100:
                insights.append("❤️ Your average heart rate during exercise is good, indicating effective workouts.")
        
        if insights:
            for insight in insights:
                st.info(insight)
        else:
            st.info("Keep logging activities to receive personalized health insights!")
    else:
        st.warning("Please create or select a user profile from the sidebar first!")

# Footer
st.markdown("---")
st.markdown("<div style='text-align: center; color: #666;'>💪 Fitness Tracker & Calorie Predictor | Built with Streamlit</div>", 
           unsafe_allow_html=True)
