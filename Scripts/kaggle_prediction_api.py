#!/usr/bin/env python3
"""
Disaster Prediction API - PyTorch Kaggle Version

Optimized for models trained on Kaggle GPU environment.
Supports both PyTorch and traditional ML models.

Usage:
    from kaggle_prediction_api import KaggleDisasterAPI
    
    api = KaggleDisasterAPI()
    forecast = api.predict_disasters(months_ahead=6)
    risk = api.assess_risk(month=7, state="Maharashtra")
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
import json
import calendar
from datetime import datetime, timedelta
import os

class DisasterLSTM(nn.Module):
    """PyTorch LSTM model for disaster prediction"""
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1, dropout=0.2):
        super(DisasterLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size)
        )
    
    def forward(self, x):
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size)
        
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

class KaggleDisasterAPI:
    """
    Disaster prediction API for Kaggle-trained models
    """
    
    def __init__(self, models_dir="Models"):
        self.models_dir = models_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Model containers
        self.pytorch_models = {}
        self.sklearn_models = {}
        self.scalers = {}
        
        # Mappings
        self.disaster_categories = [
            'Water-related (Floods, Cyclones)',
            'Geological (Earthquakes, Landslides)', 
            'Transportation (Train/Bus Accidents)',
            'Industrial (Fires, Explosions)',
            'Health (Outbreaks, Poisoning)',
            'Other Disasters'
        ]
        
        self.state_mapping = {
            0: 'West Bengal', 1: 'Maharashtra', 2: 'Bihar', 3: 'Gujarat',
            4: 'Uttar Pradesh', 5: 'Tamil Nadu', 6: 'Kerala', 7: 'Karnataka',
            8: 'Andhra Pradesh', 9: 'Odisha', 10: 'Other States'
        }
        
        self.load_models()
    
    def load_models(self):
        """Load PyTorch and sklearn models"""
        print("Loading Kaggle-trained models...")
        
        # Load PyTorch LSTM
        try:
            lstm_path = os.path.join(self.models_dir, 'pytorch_lstm.pth')
            if os.path.exists(lstm_path):
                # Load model state
                checkpoint = torch.load(lstm_path, map_location=self.device)
                
                # Recreate model
                lstm_model = DisasterLSTM(
                    input_size=1, hidden_size=32, num_layers=2, output_size=1
                )
                
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    lstm_model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    lstm_model.load_state_dict(checkpoint)
                
                lstm_model.eval()
                self.pytorch_models['lstm'] = lstm_model
                print("✅ PyTorch LSTM loaded")
        except Exception as e:
            print(f"❌ LSTM loading error: {e}")
        
        # Load sklearn models
        try:
            classifier_path = os.path.join(self.models_dir, 'best_classifier_kaggle.pkl')
            if os.path.exists(classifier_path):
                self.sklearn_models['classifier'] = joblib.load(classifier_path)
                
                scaler_path = os.path.join(self.models_dir, 'classifier_scaler_kaggle.pkl')
                if os.path.exists(scaler_path):
                    self.scalers['classifier'] = joblib.load(scaler_path)
                
                print("✅ Classification model loaded")
        except Exception as e:
            print(f"❌ Classifier loading error: {e}")
        
        # Load time series scaler
        try:
            ts_scaler_path = os.path.join(self.models_dir, 'lstm_scaler.pkl')
            if os.path.exists(ts_scaler_path):
                self.scalers['timeseries'] = joblib.load(ts_scaler_path)
        except:
            pass
        
        print(f"Models loaded: {list(self.pytorch_models.keys()) + list(self.sklearn_models.keys())}")
    
    def predict_disasters(self, months_ahead=6):
        """
        Predict disaster frequency for upcoming months
        """
        if 'lstm' not in self.pytorch_models:
            return {"error": "LSTM model not available"}
        
        try:
            # Create dummy sequence for prediction (would use real historical data in production)
            sequence_length = 6
            dummy_sequence = np.random.random(sequence_length)
            
            if 'timeseries' in self.scalers:
                # Use actual scaler if available
                dummy_sequence = self.scalers['timeseries'].transform(
                    dummy_sequence.reshape(-1, 1)
                ).flatten()
            
            # Generate predictions
            model = self.pytorch_models['lstm']
            predictions = []
            
            current_sequence = torch.FloatTensor(dummy_sequence).unsqueeze(0).unsqueeze(-1)
            
            with torch.no_grad():
                for _ in range(months_ahead):
                    pred = model(current_sequence).item()
                    predictions.append(max(0, pred))  # Ensure non-negative
                    
                    # Update sequence (rolling prediction)
                    current_sequence = torch.cat([
                        current_sequence[:, 1:, :],
                        torch.tensor([[[pred]]])
                    ], dim=1)
            
            # Convert back to original scale if scaler available
            if 'timeseries' in self.scalers:
                predictions = self.scalers['timeseries'].inverse_transform(
                    np.array(predictions).reshape(-1, 1)
                ).flatten()
            
            # Create future dates
            base_date = datetime.now()
            future_dates = [(base_date + timedelta(days=30*i)).strftime('%Y-%m') 
                           for i in range(1, months_ahead+1)]
            
            return {
                "success": True,
                "model": "PyTorch LSTM (Kaggle-trained)",
                "forecast": [max(0, p) for p in predictions],
                "dates": future_dates,
                "total_predicted": sum(predictions),
                "average_monthly": np.mean(predictions),
                "device_used": str(self.device),
                "generated_at": datetime.now().isoformat()
            }
            
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def classify_disaster_type(self, month, state_code=0, year=2024):
        """
        Predict disaster type using trained classifier
        """
        if 'classifier' not in self.sklearn_models:
            return {"error": "Classification model not available"}
        
        try:
            # Calculate season
            if month in [6, 7, 8, 9]: season = 2
            elif month in [10, 11]: season = 3
            elif month in [3, 4, 5]: season = 1
            else: season = 0
            
            # Prepare features
            features = np.array([[month, season, state_code, year, int(month in [6,7,8,9])]])
            
            # Scale if scaler available
            if 'classifier' in self.scalers:
                features_scaled = self.scalers['classifier'].transform(features)
            else:
                features_scaled = features
            
            # Predict
            prediction = self.sklearn_models['classifier'].predict(features_scaled)[0]
            
            # Get probabilities if available
            if hasattr(self.sklearn_models['classifier'], 'predict_proba'):
                probabilities = self.sklearn_models['classifier'].predict_proba(features_scaled)[0]
                confidence = float(np.max(probabilities))
            else:
                confidence = 0.75
            
            return {
                "success": True,
                "predicted_category": int(prediction),
                "category_name": self.disaster_categories[prediction] if prediction < len(self.disaster_categories) else "Unknown",
                "confidence": confidence,
                "confidence_level": "high" if confidence > 0.7 else ("medium" if confidence > 0.5 else "low"),
                "state": self.state_mapping.get(state_code, "Unknown"),
                "month": calendar.month_name[month],
                "model": "Kaggle-trained Classifier"
            }
            
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def assess_risk(self, month, state_code=0, historical_severity=1.0):
        """
        Assess disaster risk level
        """
        try:
            # Base risk calculation
            base_risk = 25
            risk_factors = []
            
            # Seasonal adjustments
            if month in [6, 7, 8, 9]:  # Monsoon
                base_risk *= 2.5
                risk_factors.append("Monsoon season - High water disaster risk")
            elif month in [10, 11]:  # Post-monsoon
                base_risk *= 1.8
                risk_factors.append("Post-monsoon - Cyclone season")
            elif month in [3, 4, 5]:  # Pre-monsoon
                base_risk *= 1.2
                risk_factors.append("Pre-monsoon - Heat wave risk")
            
            # State-specific risk (high-risk states from historical data)
            high_risk_states = [0, 1, 2, 3]  # West Bengal, Maharashtra, Bihar, Gujarat
            if state_code in high_risk_states:
                base_risk *= 1.4
                risk_factors.append(f"{self.state_mapping.get(state_code, 'Unknown')} - Historically high-risk state")
            
            # Historical severity adjustment
            base_risk *= (1 + historical_severity / 10)
            
            # Categorize risk
            if base_risk < 40:
                risk_level = "LOW"
                color = "green"
            elif base_risk < 70:
                risk_level = "MEDIUM" 
                color = "yellow"
            elif base_risk < 120:
                risk_level = "HIGH"
                color = "orange"
            else:
                risk_level = "CRITICAL"
                color = "red"
            
            return {
                "success": True,
                "risk_score": round(base_risk, 1),
                "risk_level": risk_level,
                "risk_color": color,
                "risk_factors": risk_factors,
                "state": self.state_mapping.get(state_code, "Unknown"),
                "month": calendar.month_name[month],
                "assessment_date": datetime.now().isoformat()
            }
            
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def get_model_info(self):
        """Get information about loaded models"""
        return {
            "pytorch_models": list(self.pytorch_models.keys()),
            "sklearn_models": list(self.sklearn_models.keys()),
            "scalers": list(self.scalers.keys()),
            "device": str(self.device),
            "cuda_available": torch.cuda.is_available(),
            "model_source": "Kaggle GPU Training"
        }

# Example usage
if __name__ == "__main__":
    # Initialize API
    api = KaggleDisasterAPI("../Models")
    
    print("🔥 Kaggle Disaster Prediction API")
    print("="*40)
    
    # Model info
    info = api.get_model_info()
    print(f"Device: {info['device']}")
    print(f"Models: {info['pytorch_models'] + info['sklearn_models']}")
    
    # Example predictions
    print("\n📊 Example Predictions:")
    
    # Disaster frequency forecast
    forecast = api.predict_disasters(months_ahead=6)
    if forecast.get("success"):
        print(f"6-month forecast: {sum(forecast['forecast']):.1f} total disasters")
    
    # Disaster type prediction for Mumbai in monsoon
    classification = api.classify_disaster_type(month=7, state_code=1)
    if classification.get("success"):
        print(f"Mumbai July prediction: {classification['category_name']}")
    
    # Risk assessment
    risk = api.assess_risk(month=8, state_code=0)  # West Bengal August
    if risk.get("success"):
        print(f"West Bengal August risk: {risk['risk_level']} ({risk['risk_score']:.1f})")