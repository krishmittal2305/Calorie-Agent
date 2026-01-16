# 💪 Fitness Tracker & Calorie Predictor

A production-ready, professional-grade Streamlit application for predicting calorie burn and tracking fitness activities with comprehensive health monitoring features.

## 🌟 Features

### Core Features
- **🔥 Calorie Prediction**: Accurate calorie burn prediction using XGBoost machine learning model
- **👤 User Profile Management**: Create and manage multiple user profiles with personal information
- **📊 Activity History**: Track and view all your exercise activities with detailed statistics
- **❤️ Vitals Tracker**: Log and monitor vital signs (heart rate, body temperature, blood pressure, weight)
- **📈 Analytics Dashboard**: Comprehensive data visualization with interactive charts and trends
- **🎯 Goals & Insights**: Set fitness goals and receive personalized health insights

### Innovative Features
- **BMI Calculator**: Automatic BMI calculation and categorization
- **Activity Intensity Classification**: Automatic classification of workout intensity
- **Progress Tracking**: Visual progress bars for daily, weekly, and weight goals
- **Health Insights**: AI-powered health recommendations based on your activity patterns
- **Weekly/Monthly Summaries**: Detailed summaries of your fitness journey
- **Trend Analysis**: Visualize trends in calories, heart rate, weight, and more
- **Data Persistence**: All data is saved locally for future sessions

## 🚀 Installation

1. **Clone or download this repository**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure you have the model file**:
   - Make sure `calorie_model.pkl` is in the project root directory

## 📖 Usage

1. **Run the application**:
   ```bash
   streamlit run app.py
   ```

2. **Create a user profile**:
   - Use the sidebar to create a new user profile
   - Enter your gender, age, height, and weight

3. **Predict calories**:
   - Navigate to the "Calorie Predictor" tab
   - Enter your exercise details (duration, heart rate, body temperature)
   - Get instant calorie burn predictions
   - Save activities to track your progress

4. **Track vitals**:
   - Use the "Vitals Tracker" tab to log your health metrics
   - Monitor trends over time

5. **View analytics**:
   - Check the "Analytics" tab for detailed visualizations
   - Review your progress in the "Goals & Insights" tab

## 📁 Project Structure

```
calorie-predictor/
├── app.py                 # Main Streamlit application
├── calorie_model.pkl     # Trained XGBoost model
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── user_data/            # User data directory (created automatically)
│   ├── user_profiles.json
│   ├── activities.csv
│   ├── vitals.csv
│   └── goals.json
└── calories.csv          # Training data (optional)
```

## 🎨 Features in Detail

### Calorie Predictor
- Input: Gender, Age, Height, Weight, Duration, Heart Rate, Body Temperature
- Output: Predicted calories burned with activity intensity classification
- Features: Save activities, view predictions, get recommendations

### Activity History
- Filter by date range (7 days, 30 days, 90 days, all time)
- Sort by date or calories
- View detailed statistics
- Track total calories, activities, and duration

### Vitals Tracker
- Log heart rate, body temperature, weight, blood pressure
- Track trends over time
- Receive health insights
- Automatic weight updates in profile

### Analytics Dashboard
- Interactive charts using Plotly
- Calorie burn trends
- Activity intensity distribution
- Duration vs Calories scatter plots
- Heart rate and weight trends
- Weekly summaries

### Goals & Insights
- Set daily calorie burn goals
- Set weekly activity goals
- Set target weight with target date
- Visual progress tracking
- Personalized health insights
- Consistency analysis

## 🔧 Model Information

- **Model Type**: XGBoost Regressor
- **Features**: Gender, Age, Height, Weight, Duration, Heart Rate, Body Temperature
- **Target**: Calories Burned
- **Performance**: Mean Absolute Error ~1.48 calories

## 📊 Data Storage

All user data is stored locally in the `user_data/` directory:
- **user_profiles.json**: User profile information
- **activities.csv**: Exercise activity history
- **vitals.csv**: Health vitals history
- **goals.json**: User fitness goals

## 🎯 Best Practices

1. **Regular Logging**: Log activities and vitals regularly for better insights
2. **Accurate Data**: Enter accurate measurements for better predictions
3. **Goal Setting**: Set realistic goals and track progress
4. **Review Analytics**: Regularly review analytics to understand patterns

## 🚀 Deployment

### Local Deployment
```bash
streamlit run app.py
```

### Cloud Deployment (Streamlit Cloud)
1. Push your code to GitHub
2. Connect your repository to Streamlit Cloud
3. Deploy with one click

### Docker Deployment
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

## 🔒 Privacy

- All data is stored locally on your machine
- No data is sent to external servers
- Complete privacy and data control

## 📝 License

This project is open source and available for personal and commercial use.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

## 📧 Support

For issues or questions, please open an issue in the repository.

---

**Built with ❤️ using Streamlit, XGBoost, and Plotly**
