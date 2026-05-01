"""
Machine Learning models for forex prediction
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import os

class MLPredictor:
    """Machine Learning prediction models"""
    
    def __init__(self, model_type='random_forest'):
        """
        Initialize model
        
        Args:
            model_type: 'random_forest', 'gradient_boost', 'logistic', or 'lstm'
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.trained = False
        
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
        elif model_type == 'gradient_boost':
            self.model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
        elif model_type == 'logistic':
            self.model = LogisticRegression(max_iter=1000, random_state=42)
        elif model_type == 'lstm':
            self.model = None  # Will be created during training
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def train(self, X, y, test_size=0.2, validation_split=0.2):
        """
        Train the model
        
        Args:
            X: Features
            y: Target
            test_size: Test set size
            validation_split: Validation split for LSTM
            
        Returns:
            Dictionary with metrics
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, shuffle=False
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        if self.model_type == 'lstm':
            # For LSTM, reshape data as sequences
            X_train_lstm = self._create_sequences(X_train_scaled)
            X_test_lstm = self._create_sequences(X_test_scaled)
            y_train_lstm = y_train[19:].values  # Adjust for sequence length
            y_test_lstm = y_test[19:].values
            
            self.model = self._build_lstm(X_train_lstm.shape[1:])
            
            history = self.model.fit(
                X_train_lstm, y_train_lstm,
                epochs=50,
                batch_size=32,
                validation_split=validation_split,
                verbose=0
            )
            
            y_pred = (self.model.predict(X_test_lstm) > 0.5).astype(int).flatten()
            y_test_eval = y_test_lstm
        else:
            # Train traditional ML model
            self.model.fit(X_train_scaled, y_train)
            y_pred = self.model.predict(X_test_scaled)
            y_test_eval = y_test
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test_eval, y_pred),
            'precision': precision_score(y_test_eval, y_pred, zero_division=0),
            'recall': recall_score(y_test_eval, y_pred, zero_division=0),
            'f1': f1_score(y_test_eval, y_pred, zero_division=0),
        }
        
        if self.model_type != 'lstm':
            try:
                y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
                metrics['roc_auc'] = roc_auc_score(y_test_eval, y_pred_proba)
            except:
                metrics['roc_auc'] = 0
        
        self.trained = True
        return metrics
    
    def predict(self, X):
        """
        Make predictions
        
        Args:
            X: Features
            
        Returns:
            Predictions (0 or 1)
        """
        if not self.trained:
            raise ValueError("Model not trained yet")
        
        X_scaled = self.scaler.transform(X)
        
        if self.model_type == 'lstm':
            X_scaled = self._create_sequences(X_scaled)
            predictions = (self.model.predict(X_scaled) > 0.5).astype(int).flatten()
        else:
            predictions = self.model.predict(X_scaled)
        
        return predictions
    
    def predict_proba(self, X):
        """
        Get probability predictions
        
        Args:
            X: Features
            
        Returns:
            Probabilities
        """
        if not self.trained:
            raise ValueError("Model not trained yet")
        
        X_scaled = self.scaler.transform(X)
        
        if self.model_type == 'lstm':
            X_scaled = self._create_sequences(X_scaled)
            return self.model.predict(X_scaled).flatten()
        else:
            try:
                return self.model.predict_proba(X_scaled)[:, 1]
            except:
                return self.model.predict(X_scaled)
    
    def save(self, filepath):
        """Save model"""
        dirpath = os.path.dirname(filepath)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        if self.model_type == 'lstm':
            self.model.save(filepath)
        else:
            joblib.dump(self.model, filepath)
        joblib.dump(self.scaler, filepath.replace('.pkl', '_scaler.pkl'))
        print(f"Model saved to {filepath}")
    
    def load(self, filepath):
        """Load model"""
        if self.model_type == 'lstm':
            self.model = keras.models.load_model(filepath)
        else:
            self.model = joblib.load(filepath)
        self.scaler = joblib.load(filepath.replace('.pkl', '_scaler.pkl'))
        self.trained = True
        print(f"Model loaded from {filepath}")
    
    @staticmethod
    def _create_sequences(X, seq_length=20):
        """Create sequences for LSTM"""
        sequences = []
        for i in range(len(X) - seq_length):
            sequences.append(X[i:i + seq_length])
        return np.array(sequences)
    
    def _build_lstm(self, input_shape):
        """Build LSTM model"""
        model = keras.Sequential([
            layers.LSTM(64, activation='relu', input_shape=input_shape),
            layers.Dropout(0.2),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        return model


def train_multiple_models(X, y):
    """
    Train multiple models and compare
    
    Args:
        X: Features
        y: Target
        
    Returns:
        Dictionary with results for each model
    """
    results = {}
    models = ['random_forest', 'gradient_boost', 'logistic']
    
    for model_type in models:
        print(f"\nTraining {model_type}...")
        predictor = MLPredictor(model_type=model_type)
        metrics = predictor.train(X, y)
        results[model_type] = metrics
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1: {metrics['f1']:.4f}")
    
    return results
