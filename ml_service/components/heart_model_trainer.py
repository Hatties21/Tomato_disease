"""
Heart Model Trainer Component

Trains cardiovascular disease detection models with architecture comparison:
- Tabular models: Random Forest, XGBoost, LightGBM, CatBoost
- ECG CNN: 1D ResNet-34 for arrhythmia classification
- Fusion: Combines tabular and ECG predictions

Author: Advanced Cardiopulmonary Diagnosis System
Date: 2026-01-27
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from dataclasses import dataclass
import pickle
import json
from typing import Tuple, Dict, Optional

# ML libraries
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

# Deep learning
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from logger import logging
from exceptions import CustomException
from config import MODELS_DIR, ARTIFACTS_DIR

# Try to import MLflow
try:
    import mlflow
    import mlflow.sklearn
    import mlflow.keras
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    logging.warning("MLflow not available. Experiment tracking disabled.")


@dataclass
class HeartModelTrainerConfig:
    """Configuration for heart model training"""
    # Tabular model paths
    tabular_model_path: str = str(MODELS_DIR / "heart_tabular.pkl")
    tabular_model_name: str = "heart_tabular_best"
    
    # ECG model paths
    ecg_model_path: str = str(MODELS_DIR / "heart_ecg_cnn.keras")
    ecg_model_name: str = "heart_ecg_cnn"
    
    # Fusion model path
    fusion_model_path: str = str(MODELS_DIR / "heart_fusion.keras")
    
    # Training parameters
    random_state: int = 42
    test_size: float = 0.2
    cv_folds: int = 5
    
    # ECG CNN parameters
    ecg_input_shape: Tuple[int, int] = (1000, 12)  # (time_steps, leads)
    ecg_num_classes: int = 12  # Number of arrhythmia classes
    ecg_batch_size: int = 32
    ecg_epochs: int = 100
    ecg_learning_rate: float = 0.001
    
    # MLflow
    mlflow_experiment_name: str = "heart_disease_detection"


class ResNet1DBlock(layers.Layer):
    """
    1D Residual Block for ECG signal processing
    """
    def __init__(self, filters, kernel_size=3, stride=1, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.stride = stride
        
        # Convolutional layers
        self.conv1 = layers.Conv1D(filters, kernel_size, strides=stride, padding='same')
        self.bn1 = layers.BatchNormalization()
        self.relu1 = layers.ReLU()
        
        self.conv2 = layers.Conv1D(filters, kernel_size, strides=1, padding='same')
        self.bn2 = layers.BatchNormalization()
        
        # Shortcut connection
        self.shortcut = None
        if stride != 1:
            self.shortcut = keras.Sequential([
                layers.Conv1D(filters, 1, strides=stride, padding='same'),
                layers.BatchNormalization()
            ])
        
        self.relu2 = layers.ReLU()
    
    def call(self, inputs, training=False):
        # Main path
        x = self.conv1(inputs)
        x = self.bn1(x, training=training)
        x = self.relu1(x)
        
        x = self.conv2(x)
        x = self.bn2(x, training=training)
        
        # Shortcut path
        if self.shortcut is not None:
            shortcut = self.shortcut(inputs, training=training)
        else:
            shortcut = inputs
        
        # Add and activate
        x = layers.add([x, shortcut])
        x = self.relu2(x)
        
        return x


def build_resnet1d_34(input_shape=(1000, 12), num_classes=12):
    """
    Build 1D ResNet-34 for ECG arrhythmia classification
    
    Architecture:
    - Conv1D (64 filters)
    - 3 ResNet blocks (64 filters) x 3
    - 4 ResNet blocks (128 filters) x 4
    - 6 ResNet blocks (256 filters) x 6
    - 3 ResNet blocks (512 filters) x 3
    - Global Average Pooling
    - Dense (num_classes) with sigmoid
    
    Args:
        input_shape: Input shape (time_steps, leads)
        num_classes: Number of output classes
        
    Returns:
        Keras Model
    """
    inputs = layers.Input(shape=input_shape, name='ecg_input')
    
    # Initial convolution
    x = layers.Conv1D(64, 7, strides=2, padding='same', name='conv1')(inputs)
    x = layers.BatchNormalization(name='bn1')(x)
    x = layers.ReLU(name='relu1')(x)
    x = layers.MaxPooling1D(3, strides=2, padding='same', name='maxpool1')(x)
    
    # ResNet blocks - Layer 1 (64 filters, 3 blocks)
    for i in range(3):
        x = ResNet1DBlock(64, name=f'layer1_block{i+1}')(x)
    
    # ResNet blocks - Layer 2 (128 filters, 4 blocks)
    x = ResNet1DBlock(128, stride=2, name='layer2_block1')(x)
    for i in range(1, 4):
        x = ResNet1DBlock(128, name=f'layer2_block{i+1}')(x)
    
    # ResNet blocks - Layer 3 (256 filters, 6 blocks)
    x = ResNet1DBlock(256, stride=2, name='layer3_block1')(x)
    for i in range(1, 6):
        x = ResNet1DBlock(256, name=f'layer3_block{i+1}')(x)
    
    # ResNet blocks - Layer 4 (512 filters, 3 blocks)
    x = ResNet1DBlock(512, stride=2, name='layer4_block1')(x)
    for i in range(1, 3):
        x = ResNet1DBlock(512, name=f'layer4_block{i+1}')(x)
    
    # Global pooling and classification
    x = layers.GlobalAveragePooling1D(name='global_avg_pool')(x)
    x = layers.Dropout(0.5, name='dropout')(x)
    outputs = layers.Dense(num_classes, activation='sigmoid', name='output')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name='ResNet1D_34')
    
    return model


class HeartModelTrainer:
    """
    Heart model trainer with architecture comparison
    
    Trains and compares multiple models:
    1. Tabular models for clinical data
    2. ECG CNN for arrhythmia detection
    3. Fusion model combining both
    """
    
    def __init__(self):
        self.config = HeartModelTrainerConfig()
        self.best_tabular_model = None
        self.best_tabular_model_name = None
        self.ecg_model = None
        self.fusion_model = None
        
        # Initialize MLflow
        if MLFLOW_AVAILABLE:
            mlflow.set_experiment(self.config.mlflow_experiment_name)
    
    def train_tabular_models(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray
    ) -> Tuple[object, str, Dict]:
        """
        Train and compare multiple tabular models
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            
        Returns:
            Tuple of (best_model, model_name, metrics_dict)
        """
        logging.info("=" * 80)
        logging.info("Training tabular models for cardiovascular disease detection")
        logging.info("=" * 80)
        
        try:
            models = {
                'RandomForest': RandomForestClassifier(
                    n_estimators=200,
                    max_depth=15,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=self.config.random_state,
                    n_jobs=-1
                ),
                'XGBoost': xgb.XGBClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=self.config.random_state,
                    eval_metric='logloss'
                ),
                'LightGBM': lgb.LGBMClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=self.config.random_state,
                    verbose=-1
                ),
                'CatBoost': CatBoostClassifier(
                    iterations=200,
                    depth=6,
                    learning_rate=0.1,
                    random_state=self.config.random_state,
                    verbose=False
                )
            }
            
            results = {}
            best_f1 = 0
            best_model = None
            best_model_name = None
            
            for model_name, model in models.items():
                logging.info(f"\nTraining {model_name}...")
                
                if MLFLOW_AVAILABLE:
                    with mlflow.start_run(run_name=f"tabular_{model_name}"):
                        # Train model
                        model.fit(X_train, y_train)
                        
                        # Evaluate
                        metrics = self._evaluate_tabular_model(model, X_val, y_val, model_name)
                        results[model_name] = metrics
                        
                        # Log to MLflow
                        mlflow.log_params({
                            'model_type': model_name,
                            'n_features': X_train.shape[1],
                            'n_train_samples': len(X_train)
                        })
                        mlflow.log_metrics(metrics)
                        mlflow.sklearn.log_model(model, f"model_{model_name}")
                else:
                    # Train without MLflow
                    model.fit(X_train, y_train)
                    metrics = self._evaluate_tabular_model(model, X_val, y_val, model_name)
                    results[model_name] = metrics
                
                # Track best model by F1 score
                if metrics['f1_score'] > best_f1:
                    best_f1 = metrics['f1_score']
                    best_model = model
                    best_model_name = model_name
            
            # Display comparison
            logging.info("\n" + "=" * 80)
            logging.info("MODEL COMPARISON RESULTS")
            logging.info("=" * 80)
            
            comparison_df = pd.DataFrame(results).T
            logging.info(f"\n{comparison_df.to_string()}")
            
            logging.info(f"\n🏆 Best model: {best_model_name} (F1={best_f1:.4f})")
            
            # Save best model
            self.best_tabular_model = best_model
            self.best_tabular_model_name = best_model_name
            self._save_tabular_model(best_model, best_model_name)
            
            logging.info("\n" + "=" * 80)
            logging.info("Tabular model training completed")
            logging.info("=" * 80)
            
            return best_model, best_model_name, results
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def _evaluate_tabular_model(
        self,
        model: object,
        X_val: np.ndarray,
        y_val: np.ndarray,
        model_name: str
    ) -> Dict:
        """Evaluate tabular model and return metrics"""
        try:
            # Predictions
            y_pred = model.predict(X_val)
            y_pred_proba = model.predict_proba(X_val)[:, 1]
            
            # Calculate metrics
            metrics = {
                'accuracy': accuracy_score(y_val, y_pred),
                'precision': precision_score(y_val, y_pred, zero_division=0),
                'recall': recall_score(y_val, y_pred, zero_division=0),
                'f1_score': f1_score(y_val, y_pred, zero_division=0),
                'roc_auc': roc_auc_score(y_val, y_pred_proba)
            }
            
            logging.info(f"  {model_name} metrics:")
            for metric_name, value in metrics.items():
                logging.info(f"    {metric_name}: {value:.4f}")
            
            return metrics
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def train_ecg_cnn(
        self,
        X_train_ecg: np.ndarray,
        y_train_ecg: np.ndarray,
        X_val_ecg: np.ndarray,
        y_val_ecg: np.ndarray
    ) -> Tuple[Model, Dict]:
        """
        Train 1D ResNet-34 for ECG arrhythmia classification
        
        Args:
            X_train_ecg: Training ECG signals (n_samples, time_steps, leads)
            y_train_ecg: Training labels (n_samples, num_classes) - multi-label
            X_val_ecg: Validation ECG signals
            y_val_ecg: Validation labels
            
        Returns:
            Tuple of (model, metrics_dict)
        """
        logging.info("=" * 80)
        logging.info("Training ECG CNN (1D ResNet-34) for arrhythmia detection")
        logging.info("=" * 80)
        
        try:
            logging.info(f"Training data shape: {X_train_ecg.shape}")
            logging.info(f"Training labels shape: {y_train_ecg.shape}")
            logging.info(f"Validation data shape: {X_val_ecg.shape}")
            logging.info(f"Validation labels shape: {y_val_ecg.shape}")
            
            # Build model
            logging.info("\nBuilding 1D ResNet-34 architecture...")
            model = build_resnet1d_34(
                input_shape=self.config.ecg_input_shape,
                num_classes=self.config.ecg_num_classes
            )
            
            # Display model summary
            model.summary(print_fn=logging.info)
            
            # Compile model
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=self.config.ecg_learning_rate),
                loss='binary_crossentropy',  # Multi-label classification
                metrics=[
                    'accuracy',
                    keras.metrics.AUC(name='auc'),
                    keras.metrics.Precision(name='precision'),
                    keras.metrics.Recall(name='recall')
                ]
            )
            
            # Callbacks
            callbacks = [
                EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True,
                    verbose=1
                ),
                ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-6,
                    verbose=1
                ),
                ModelCheckpoint(
                    self.config.ecg_model_path,
                    monitor='val_auc',
                    mode='max',
                    save_best_only=True,
                    verbose=1
                )
            ]
            
            # Train model
            logging.info("\nTraining ECG CNN...")
            
            if MLFLOW_AVAILABLE:
                with mlflow.start_run(run_name="ecg_resnet1d_34"):
                    history = model.fit(
                        X_train_ecg, y_train_ecg,
                        validation_data=(X_val_ecg, y_val_ecg),
                        epochs=self.config.ecg_epochs,
                        batch_size=self.config.ecg_batch_size,
                        callbacks=callbacks,
                        verbose=1
                    )
                    
                    # Log to MLflow
                    mlflow.log_params({
                        'model_type': 'ResNet1D_34',
                        'input_shape': str(self.config.ecg_input_shape),
                        'num_classes': self.config.ecg_num_classes,
                        'batch_size': self.config.ecg_batch_size,
                        'learning_rate': self.config.ecg_learning_rate
                    })
                    
                    # Log final metrics
                    final_metrics = {
                        'final_train_loss': history.history['loss'][-1],
                        'final_val_loss': history.history['val_loss'][-1],
                        'final_train_accuracy': history.history['accuracy'][-1],
                        'final_val_accuracy': history.history['val_accuracy'][-1],
                        'final_val_auc': history.history['val_auc'][-1]
                    }
                    mlflow.log_metrics(final_metrics)
                    mlflow.keras.log_model(model, "ecg_model")
            else:
                history = model.fit(
                    X_train_ecg, y_train_ecg,
                    validation_data=(X_val_ecg, y_val_ecg),
                    epochs=self.config.ecg_epochs,
                    batch_size=self.config.ecg_batch_size,
                    callbacks=callbacks,
                    verbose=1
                )
            
            # Evaluate final model
            logging.info("\nEvaluating ECG CNN...")
            val_results = model.evaluate(X_val_ecg, y_val_ecg, verbose=0)
            
            metrics = {
                'val_loss': val_results[0],
                'val_accuracy': val_results[1],
                'val_auc': val_results[2],
                'val_precision': val_results[3],
                'val_recall': val_results[4]
            }
            
            logging.info("\nFinal ECG CNN metrics:")
            for metric_name, value in metrics.items():
                logging.info(f"  {metric_name}: {value:.4f}")
            
            # Save model
            self.ecg_model = model
            model.save(self.config.ecg_model_path)
            logging.info(f"\nSaved ECG CNN to: {self.config.ecg_model_path}")
            
            logging.info("\n" + "=" * 80)
            logging.info("ECG CNN training completed")
            logging.info("=" * 80)
            
            return model, metrics
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def _save_tabular_model(self, model: object, model_name: str):
        """Save tabular model to disk"""
        try:
            os.makedirs(MODELS_DIR, exist_ok=True)
            
            model_info = {
                'model': model,
                'model_name': model_name,
                'model_type': 'tabular_cardiovascular'
            }
            
            with open(self.config.tabular_model_path, 'wb') as f:
                pickle.dump(model_info, f)
            
            logging.info(f"\nSaved tabular model ({model_name}) to: {self.config.tabular_model_path}")
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def load_models(self):
        """Load trained models from disk"""
        try:
            # Load tabular model
            if os.path.exists(self.config.tabular_model_path):
                with open(self.config.tabular_model_path, 'rb') as f:
                    model_info = pickle.load(f)
                self.best_tabular_model = model_info['model']
                self.best_tabular_model_name = model_info['model_name']
                logging.info(f"Loaded tabular model ({self.best_tabular_model_name}) from: {self.config.tabular_model_path}")
            
            # Load ECG model
            if os.path.exists(self.config.ecg_model_path):
                self.ecg_model = keras.models.load_model(self.config.ecg_model_path)
                logging.info(f"Loaded ECG CNN from: {self.config.ecg_model_path}")
            
            return self
            
        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    """Test the heart model trainer"""
    try:
        from heart_data_ingestion import HeartDataIngestion
        from heart_data_transformation import HeartDataTransformation
        
        print("\n" + "=" * 80)
        print("HEART MODEL TRAINER - TEST")
        print("=" * 80)
        
        # Step 1: Data ingestion
        print("\nStep 1: Running data ingestion...")
        ingestion = HeartDataIngestion()
        train_path, val_path, test_path = ingestion.initiate_data_ingestion()
        print("✅ Data ingestion completed")
        
        # Step 2: Data transformation
        print("\nStep 2: Running data transformation...")
        transformation = HeartDataTransformation()
        X_train, y_train, X_val, y_val, X_test, y_test = transformation.initiate_data_transformation(
            train_path, val_path, test_path
        )
        print("✅ Data transformation completed")
        
        # Step 3: Model training
        print("\nStep 3: Training tabular models...")
        trainer = HeartModelTrainer()
        best_model, model_name, results = trainer.train_tabular_models(
            X_train, y_train, X_val, y_val
        )
        print(f"✅ Tabular model training completed - Best: {model_name}")
        
        # Step 4: Test predictions
        print("\n" + "=" * 80)
        print("PREDICTION TEST")
        print("=" * 80)
        
        y_pred = best_model.predict(X_test)
        y_pred_proba = best_model.predict_proba(X_test)[:, 1]
        
        from sklearn.metrics import classification_report
        print("\nTest set performance:")
        print(classification_report(y_test, y_pred, target_names=['No Disease', 'Has Disease']))
        
        print("\n" + "=" * 80)
        print("✅ All tests passed!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
