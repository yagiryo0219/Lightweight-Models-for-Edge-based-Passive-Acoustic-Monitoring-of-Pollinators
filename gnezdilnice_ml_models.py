import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
import xgboost as xgb

class MLModelFactory:
    """Factory class for machine learning models"""
    
    @staticmethod
    def create_model(model_name, random_state=42):
        """Create machine learning model based on specified model name"""
        
        if model_name == 'svm_rbf':
            return SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                probability=True,  # To use predict_proba
                random_state=random_state
            )
        
        elif model_name == 'svm_linear':
            return SVC(
                kernel='linear',
                C=1.0,
                probability=True,
                random_state=random_state
            )
        
        elif model_name == 'random_forest':
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=None,
                min_samples_split=2,
                min_samples_leaf=1,
                random_state=random_state,
                n_jobs=-1
            )
        
        elif model_name == 'xgboost':
            return xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=1.0,
                colsample_bytree=1.0,
                random_state=random_state,
                eval_metric='logloss',
                use_label_encoder=False
            )
        
        elif model_name == 'logistic_regression':
            return LogisticRegression(
                C=1.0,
                solver='liblinear',
                random_state=random_state,
                max_iter=1000
            )
        
        elif model_name == 'knn':
            return KNeighborsClassifier(
                n_neighbors=5,
                weights='uniform',
                algorithm='auto'
            )
        
        else:
            raise ValueError(f"Unsupported ML model: {model_name}")
    
    @staticmethod
    def get_available_models():
        """Return list of available machine learning models"""
        return ['svm_rbf', 'svm_linear', 'random_forest', 'xgboost', 
                'logistic_regression', 'knn']

def is_ml_model(model_name):
    """Determine if specified model name is a machine learning model"""
    return model_name in MLModelFactory.get_available_models()
