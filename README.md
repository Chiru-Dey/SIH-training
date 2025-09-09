# 🌪️ Natural Disaster Prediction AI System

## 📋 Overview
AI-powered system for predicting natural disasters in India using historical data from 1990-2021. This comprehensive system includes data cleaning, analysis, feature engineering, multiple ML/DL models, and a production-ready prediction pipeline.

## 🗂️ Project Structure
```
📁 SIH/
├── 📄 requirements.txt                    # Python dependencies
├── 📄 README.md                          # This file
├── 📁 Datasets/                          # Raw data files
│   └── 📄 Natural_Disasters_in_India.csv # Source dataset (212 disasters, 1990-2021)
├── 📁 Notebooks/                         # Jupyter notebooks (run in order 1-5)
│   ├── 📓 1_Data_Cleaning_Preprocessing.ipynb        # Data cleaning & standardization
│   ├── 📓 2_Data_Analysis_Visualization.ipynb        # Comprehensive EDA & insights
│   ├── 📓 3_Feature_Engineering_ML.ipynb             # Advanced feature creation
│   ├── 📓 4_AI_Model_Development_Training.ipynb      # ML/DL model training
│   ├── 📓 5_Model_Evaluation_Prediction_Pipeline.ipynb # Evaluation & deployment
│   └── 📓 Data Analysis.ipynb                        # Your original notebook
├── 📁 Data_Processed/                    # Cleaned and engineered datasets
├── 📁 Models/                           # Trained ML models (.pkl, .h5 files)
├── 📁 Reports/                          # Analysis reports and documentation
├── 📁 Scripts/                          # Production deployment scripts
└── 📁 .venv/                           # Virtual environment
```

## 🚀 Quick Start Guide

### Step 1: Environment Setup
```bash
# Install Python dependencies
pip install -r requirements.txt

# OR if using conda
conda install --file requirements.txt
```

### Step 2: Run Notebooks Sequentially
Execute the notebooks in order to build your complete disaster prediction system:

1. **Notebook 1**: Data Cleaning & Preprocessing
2. **Notebook 2**: Data Analysis & Visualization  
3. **Notebook 3**: Feature Engineering for ML
4. **Notebook 4**: AI Model Development & Training
5. **Notebook 5**: Model Evaluation & Prediction Pipeline

### Step 3: Use the Prediction API
```python
# Example usage
from Scripts.disaster_prediction_api import DisasterPredictionAPI

# Initialize the API
api = DisasterPredictionAPI()

# Get 6-month disaster frequency forecast
forecast = api.predict_disaster_frequency(months_ahead=6)

# Assess risk for Mumbai during monsoon season
risk = api.assess_risk(month=7, state="Maharashtra")
```

## 🤖 AI Models Included

### 📈 Time Series Forecasting Models
- **ARIMA Model** - Statistical approach for disaster frequency prediction
- **LSTM Neural Network** - Deep learning for temporal pattern recognition
- **Prophet** - Facebook's advanced time series forecasting (optional)

### 📊 Classification Models
- **Random Forest** - Ensemble tree-based classifier
- **XGBoost** - Gradient boosting for structured data
- **Deep Neural Network** - Multi-layer perceptron
- **Ensemble Classifier** - Voting combination of best models
- **Logistic Regression** - Linear probabilistic classifier

### ⚠️ Risk Assessment Models
- **Random Forest Regressor** - Ensemble approach for impact prediction
- **XGBoost Regressor** - Gradient boosting for regression
- **Deep Neural Network** - Multi-layer regression network
- **Ensemble Regressor** - Combined predictions

## ✨ Key Features

### 🔮 **Disaster Forecasting**
- Monthly disaster frequency predictions
- Seasonal pattern analysis
- Long-term trend forecasting
- Confidence intervals and uncertainty quantification

### 📍 **Geographic Risk Assessment**
- State-wise disaster risk evaluation
- Regional vulnerability mapping
- Location-specific early warning alerts
- Historical disaster hotspot identification

### 🏷️ **Disaster Type Classification**
- Predict disaster categories based on conditions
- Natural disasters (floods, earthquakes, cyclones)
- Human-caused disasters (industrial, transportation)
- Multi-class probability predictions

### 🚨 **Early Warning System**
- Automated risk alerts
- Seasonal monitoring
- State-specific recommendations
- Configurable warning thresholds

### 📊 **Interactive Dashboards**
- Real-time prediction visualization
- Historical trend analysis
- Risk assessment matrices
- Performance monitoring

## 📊 Model Performance

Based on historical validation (performance may vary with your specific runs):

| Model Type | Primary Metric | Expected Range |
|------------|----------------|----------------|
| Time Series (ARIMA) | R² Score | 0.3 - 0.8 |
| Time Series (LSTM) | R² Score | 0.4 - 0.7 |
| Classification | Accuracy | 65% - 85% |
| Risk Assessment | MAE | 15 - 50 |

## 🛠️ Technical Architecture

### Data Processing Pipeline
1. **Raw Data** → Data Cleaning → Feature Engineering → Model Training → Predictions
2. **NLP Processing** for disaster descriptions using TF-IDF and text statistics
3. **Temporal Features** with cyclical encoding for seasonal patterns
4. **Geographic Features** with state encodings and regional clustering

### Model Training Strategy
- **Cross-validation** for robust performance estimation
- **Time series validation** to prevent data leakage
- **Ensemble methods** for improved accuracy and robustness
- **Hyperparameter tuning** for optimal performance

## 💡 Usage Examples

### Example 1: Get Disaster Forecast
```python
api = DisasterPredictionAPI()
forecast = api.predict_disaster_frequency(months_ahead=6)
print(f"Expected disasters in next 6 months: {forecast['total_predicted']:.1f}")
```

### Example 2: Risk Assessment
```python
# Assess risk for West Bengal during monsoon
risk = api.assess_risk(month=8, state="West Bengal")
print(f"Risk Level: {risk['risk_level']} ({risk['risk_score']:.1f})")
```

### Example 3: Early Warning System
```python
# Generate warnings for high-risk scenarios
warnings = api.generate_early_warning(state_code=9, month=7)  # West Bengal, July
for warning in warnings:
    print(f"Alert: {warning['message']}")
```

## 🔄 Model Retraining

To update models with new disaster data:
1. Add new disaster records to the dataset
2. Run notebooks 1-4 to retrain all models
3. Validate performance in notebook 5
4. Deploy updated models to production

## ⚠️ Important Limitations

- **Historical Basis**: Predictions based on 1990-2021 patterns
- **Climate Change**: May affect long-term accuracy as climate patterns shift
- **Data Quality**: Limited by completeness of historical disaster records
- **Geographic Scope**: Optimized for Indian subcontinent disaster patterns
- **Extreme Events**: Novel disaster patterns may not be well predicted

## 🤝 Contributing

1. **Data Updates**: Add new disaster records to improve predictions
2. **Model Enhancement**: Implement new algorithms or improve existing ones
3. **Feature Engineering**: Add weather data, satellite imagery, or economic indicators
4. **Validation**: Test predictions against real-world outcomes
5. **Documentation**: Improve guides and add use cases

## 📖 Resources

- **Dataset Source**: Historical natural disasters in India (1990-2021)
- **Model Documentation**: See `Reports/` folder for detailed analysis
- **API Documentation**: Check `Scripts/disaster_prediction_api.py` for usage
- **Performance Reports**: Available in `Reports/model_performance_summary.json`

## 📞 Support

For questions about the disaster prediction system:
1. Review the notebook documentation
2. Check the `Reports/` folder for detailed analysis
3. Examine example predictions in Notebook 5
4. Reference the API script for implementation details

---

**🎯 Goal**: Help emergency management authorities and researchers predict and prepare for natural disasters using AI-driven insights from historical patterns.

**🔬 Research Note**: This system is designed for educational and research purposes. For production disaster management, integrate with real-time weather data, satellite imagery, and official meteorological services.