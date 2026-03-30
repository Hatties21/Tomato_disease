"""
Model evaluation component with MLflow tracking
Tracks experiments, logs metrics, and registers models
"""
import os
import sys
import mlflow
import mlflow.sklearn
import mlflow.keras
from urllib.parse import urlparse
from pathlib import Path

# Import custom modules
import sys
sys.path.append(str(Path(__file__).parent.parent))
from logger import get_logger
from exceptions import ModelEvaluationException

# Create logger
logger = get_logger(__name__, "training")


class ModelEvaluation:
    """
    Model evaluation with MLflow tracking
    Logs metrics, parameters, and artifacts to MLflow
    """
    
    def __init__(self, experiment_name: str = "cardiopulmonary-diagnosis"):
        """
        Initialize model evaluation
        
        Args:
            experiment_name: Name of MLflow experiment
        """
        self.experiment_name = experiment_name
        
        # Set MLflow tracking URI (can be overridden by environment variable)
        mlflow_uri = os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000')
        mlflow.set_tracking_uri(mlflow_uri)
        
        # Set experiment
        mlflow.set_experiment(experiment_name)
        
        logger.info(f"MLflow tracking URI: {mlflow_uri}")
        logger.info(f"MLflow experiment: {experiment_name}")
    
    def eval_metrics_classification(self, y_true, y_pred, y_pred_proba=None):
        """
        Calculate classification metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (optional)
        
        Returns:
            dict: Dictionary of metrics
        """
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, 
            f1_score, roc_auc_score, confusion_matrix
        )
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }
        
        # Add AUC if probabilities provided
        if y_pred_proba is not None:
            try:
                metrics['auc'] = roc_auc_score(y_true, y_pred_proba, average='weighted', multi_class='ovr')
            except:
                pass
        
        return metrics
    
    def log_sklearn_model(self, model, X_test, y_test, model_name: str, params: dict = None):
        """
        Evaluate and log sklearn model to MLflow
        
        Args:
            model: Trained sklearn model
            X_test: Test features
            y_test: Test labels
            model_name: Name for the model
            params: Model hyperparameters (optional)
        
        Returns:
            dict: Evaluation metrics
        """
        try:
            tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme
            
            with mlflow.start_run(run_name=model_name):
                # Log parameters
                if params:
                    mlflow.log_params(params)
                
                # Make predictions
                y_pred = model.predict(X_test)
                
                # Get probabilities if available
                y_pred_proba = None
                if hasattr(model, 'predict_proba'):
                    y_pred_proba = model.predict_proba(X_test)
                    if len(y_pred_proba.shape) > 1 and y_pred_proba.shape[1] == 2:
                        y_pred_proba = y_pred_proba[:, 1]  # Binary classification
                
                # Calculate metrics
                metrics = self.eval_metrics_classification(y_test, y_pred, y_pred_proba)
                
                # Log metrics
                for metric_name, metric_value in metrics.items():
                    mlflow.log_metric(metric_name, metric_value)
                
                logger.info(f"Model: {model_name}")
                logger.info(f"Metrics: {metrics}")
                
                # Log model
                if tracking_url_type_store != "file":
                    mlflow.sklearn.log_model(
                        model, 
                        "model", 
                        registered_model_name=f"{self.experiment_name}_{model_name}"
                    )
                else:
                    mlflow.sklearn.log_model(model, "model")
                
                return metrics
                
        except Exception as e:
            logger.error(f"Error in model evaluation: {str(e)}")
            raise ModelEvaluationException(e, sys)
    
    def log_keras_model(self, model, X_test, y_test, model_name: str, params: dict = None):
        """
        Evaluate and log Keras model to MLflow
        
        Args:
            model: Trained Keras model
            X_test: Test features
            y_test: Test labels
            model_name: Name for the model
            params: Model hyperparameters (optional)
        
        Returns:
            dict: Evaluation metrics
        """
        try:
            tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme
            
            with mlflow.start_run(run_name=model_name):
                # Log parameters
                if params:
                    mlflow.log_params(params)
                
                # Make predictions
                y_pred_proba = model.predict(X_test, verbose=0)
                
                # Convert probabilities to labels
                if len(y_pred_proba.shape) > 1 and y_pred_proba.shape[1] > 1:
                    y_pred = y_pred_proba.argmax(axis=1)
                else:
                    y_pred = (y_pred_proba > 0.5).astype(int).flatten()
                
                # Calculate metrics
                metrics = self.eval_metrics_classification(y_test, y_pred, y_pred_proba)
                
                # Log metrics
                for metric_name, metric_value in metrics.items():
                    mlflow.log_metric(metric_name, metric_value)
                
                logger.info(f"Model: {model_name}")
                logger.info(f"Metrics: {metrics}")
                
                # Log model
                if tracking_url_type_store != "file":
                    mlflow.keras.log_model(
                        model, 
                        "model", 
                        registered_model_name=f"{self.experiment_name}_{model_name}"
                    )
                else:
                    mlflow.keras.log_model(model, "model")
                
                return metrics
                
        except Exception as e:
            logger.error(f"Error in model evaluation: {str(e)}")
            raise ModelEvaluationException(e, sys)


# Example usage
if __name__ == "__main__":
    print("✅ Model evaluation module created")
    print("📊 MLflow tracking enabled")
    print("\nUsage:")
    print("  evaluator = ModelEvaluation('my-experiment')")
    print("  metrics = evaluator.log_sklearn_model(model, X_test, y_test, 'RandomForest')")
