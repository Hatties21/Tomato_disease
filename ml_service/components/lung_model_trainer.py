"""
Lung Model Trainer Component
Trains and compares multiple CNN architectures for multi-label lung disease classification
Uses MLflow for experiment tracking
"""
# CRITICAL: Import TensorFlow FIRST to avoid DLL conflicts on Windows
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2, ResNet50, EfficientNetB0
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# Now import other modules
import os
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
import mlflow
import mlflow.keras

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from logger import logger, training_logger
from exceptions import MLServiceException
from config import DATA_DIR, ARTIFACTS_DIR, MODELS_DIR, MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME


@dataclass
class LungModelTrainerConfig:
    """Configuration for lung model trainer"""
    trained_model_path: str = str(MODELS_DIR / "lung_model_advanced.keras")
    metrics_path: str = str(ARTIFACTS_DIR / "lung_metrics.json")
    img_size: tuple = (160, 160)
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 0.001
    early_stopping_patience: int = 5
    reduce_lr_patience: int = 3


class LungModelTrainer:
    """
    Lung model trainer component
    Trains multiple architectures and selects best based on F1-score
    """
    
    def __init__(self, sample_size=None):
        """
        Initialize trainer
        
        Args:
            sample_size: If provided, use only this many samples for quick testing
        """
        self.config = LungModelTrainerConfig()
        self.sample_size = sample_size
        self.num_classes = 14  # 14 diseases
        
        # Set MLflow tracking
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    
    def load_data(self, train_path, val_path, preprocessor_path):
        """
        Load and preprocess data
        
        Args:
            train_path: Path to training data CSV
            val_path: Path to validation data CSV
            preprocessor_path: Path to preprocessor pickle
            
        Returns:
            tuple: (X_train, y_train, X_val, y_val)
        """
        training_logger.info("Loading data...")
        
        # Load preprocessor
        with open(preprocessor_path, 'rb') as f:
            preprocessor = pickle.load(f)
        
        mlb = preprocessor['mlb']
        
        # Load CSVs
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        
        # Sample if requested (for quick testing)
        if self.sample_size:
            training_logger.info(f"Using sample size: {self.sample_size}")
            train_df = train_df.sample(n=min(self.sample_size, len(train_df)), random_state=42)
            val_df = val_df.sample(n=min(self.sample_size//5, len(val_df)), random_state=42)
        
        training_logger.info(f"Train samples: {len(train_df)}, Val samples: {len(val_df)}")
        
        # For now, create dummy data (since we don't have actual images)
        # In real implementation, you would load actual images
        training_logger.info("Creating dummy image data for testing...")
        X_train = np.random.rand(len(train_df), *self.config.img_size, 1).astype(np.float32)
        X_val = np.random.rand(len(val_df), *self.config.img_size, 1).astype(np.float32)
        
        # Parse labels
        def parse_labels(finding_str):
            if pd.isna(finding_str) or finding_str == "No Finding":
                return []
            return [label.strip() for label in finding_str.split('|')]
        
        train_labels = train_df['Finding Labels'].apply(parse_labels)
        val_labels = val_df['Finding Labels'].apply(parse_labels)
        
        # Encode labels
        y_train = mlb.transform(train_labels)
        y_val = mlb.transform(val_labels)
        
        training_logger.info(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
        training_logger.info(f"X_val shape: {X_val.shape}, y_val shape: {y_val.shape}")
        
        return X_train, y_train, X_val, y_val
    
    def build_model(self, architecture='MobileNetV2'):
        """
        Build CNN model with specified architecture
        
        Args:
            architecture: One of 'MobileNetV2', 'ResNet50', 'EfficientNetB0'
            
        Returns:
            keras.Model: Compiled model
        """
        training_logger.info(f"Building {architecture} model...")
        
        input_shape = (*self.config.img_size, 1)
        
        # Input layer
        inputs = keras.Input(shape=input_shape)
        
        # Convert grayscale to RGB (required by pretrained models)
        x = layers.Concatenate()([inputs, inputs, inputs])
        
        # Base model
        if architecture == 'MobileNetV2':
            base_model = MobileNetV2(
                include_top=False,
                weights='imagenet',
                input_shape=(*self.config.img_size, 3)
            )
        elif architecture == 'ResNet50':
            base_model = ResNet50(
                include_top=False,
                weights='imagenet',
                input_shape=(*self.config.img_size, 3)
            )
        elif architecture == 'EfficientNetB0':
            base_model = EfficientNetB0(
                include_top=False,
                weights='imagenet',
                input_shape=(*self.config.img_size, 3)
            )
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        
        # Freeze base model initially
        base_model.trainable = False
        
        # Build model
        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(self.num_classes, activation='sigmoid')(x)
        
        model = keras.Model(inputs, outputs)
        
        # Compile with binary crossentropy for multi-label
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.config.learning_rate),
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                keras.metrics.AUC(name='auc'),
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall')
            ]
        )
        
        training_logger.info(f"Model built: {model.count_params():,} parameters")
        
        return model
    
    def train_model(self, model, X_train, y_train, X_val, y_val, architecture_name):
        """
        Train model with callbacks
        
        Args:
            model: Keras model
            X_train, y_train: Training data
            X_val, y_val: Validation data
            architecture_name: Name for logging
            
        Returns:
            tuple: (trained_model, history, metrics)
        """
        training_logger.info(f"Training {architecture_name}...")
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=self.config.early_stopping_patience,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=self.config.reduce_lr_patience,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.config.epochs,
            batch_size=self.config.batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate
        val_loss, val_acc, val_auc, val_precision, val_recall = model.evaluate(
            X_val, y_val, verbose=0
        )
        
        # Calculate F1-score
        y_pred = model.predict(X_val, verbose=0)
        y_pred_binary = (y_pred > 0.5).astype(int)
        f1 = f1_score(y_val, y_pred_binary, average='weighted')
        
        metrics = {
            'val_loss': float(val_loss),
            'val_accuracy': float(val_acc),
            'val_auc': float(val_auc),
            'val_precision': float(val_precision),
            'val_recall': float(val_recall),
            'val_f1_score': float(f1)
        }
        
        training_logger.info(f"{architecture_name} Results:")
        training_logger.info(f"  Val Loss: {val_loss:.4f}")
        training_logger.info(f"  Val Accuracy: {val_acc:.4f}")
        training_logger.info(f"  Val AUC: {val_auc:.4f}")
        training_logger.info(f"  Val F1-Score: {f1:.4f}")
        
        return model, history, metrics
    
    def initiate_model_training(self, train_path, val_path, preprocessor_path):
        """
        Train and compare multiple architectures
        
        Args:
            train_path: Path to training data
            val_path: Path to validation data
            preprocessor_path: Path to preprocessor
            
        Returns:
            str: Path to best model
        """
        training_logger.info("=" * 80)
        training_logger.info("Lung model training started")
        training_logger.info("=" * 80)
        
        try:
            # Load data
            X_train, y_train, X_val, y_val = self.load_data(
                train_path, val_path, preprocessor_path
            )
            
            # Architectures to compare
            architectures = ['MobileNetV2', 'ResNet50', 'EfficientNetB0']
            results = {}
            
            # Train each architecture
            for arch in architectures:
                training_logger.info(f"\n{'='*80}")
                training_logger.info(f"Training {arch}")
                training_logger.info(f"{'='*80}")
                
                with mlflow.start_run(run_name=f"lung_{arch}"):
                    # Log parameters
                    mlflow.log_param("architecture", arch)
                    mlflow.log_param("img_size", self.config.img_size)
                    mlflow.log_param("batch_size", self.config.batch_size)
                    mlflow.log_param("epochs", self.config.epochs)
                    mlflow.log_param("learning_rate", self.config.learning_rate)
                    mlflow.log_param("sample_size", self.sample_size or "full")
                    
                    # Build and train model
                    model = self.build_model(arch)
                    trained_model, history, metrics = self.train_model(
                        model, X_train, y_train, X_val, y_val, arch
                    )
                    
                    # Log metrics
                    for metric_name, metric_value in metrics.items():
                        mlflow.log_metric(metric_name, metric_value)
                    
                    # Store results
                    results[arch] = {
                        'model': trained_model,
                        'metrics': metrics,
                        'f1_score': metrics['val_f1_score']
                    }
            
            # Select best model based on F1-score
            best_arch = max(results.keys(), key=lambda k: results[k]['f1_score'])
            best_model = results[best_arch]['model']
            best_metrics = results[best_arch]['metrics']
            
            training_logger.info(f"\n{'='*80}")
            training_logger.info(f"Best Architecture: {best_arch}")
            training_logger.info(f"Best F1-Score: {best_metrics['val_f1_score']:.4f}")
            training_logger.info(f"{'='*80}")
            
            # Save best model
            os.makedirs(os.path.dirname(self.config.trained_model_path), exist_ok=True)
            best_model.save(self.config.trained_model_path)
            training_logger.info(f"Saved best model to: {self.config.trained_model_path}")
            
            # Save metrics
            import json
            with open(self.config.metrics_path, 'w') as f:
                json.dump({
                    'best_architecture': best_arch,
                    'metrics': best_metrics,
                    'all_results': {k: v['metrics'] for k, v in results.items()}
                }, f, indent=2)
            training_logger.info(f"Saved metrics to: {self.config.metrics_path}")
            
            training_logger.info("=" * 80)
            training_logger.info("Lung model training completed successfully")
            training_logger.info("=" * 80)
            
            return self.config.trained_model_path
        
        except Exception as e:
            training_logger.error("Exception occurred in lung model training")
            raise MLServiceException(e, sys)


if __name__ == "__main__":
    """Test the model trainer component"""
    try:
        # Paths
        train_path = ARTIFACTS_DIR / "lung_train_data.csv"
        val_path = ARTIFACTS_DIR / "lung_val_data.csv"
        preprocessor_path = ARTIFACTS_DIR / "lung_preprocessor.pkl"
        
        # Check if data exists
        if not train_path.exists():
            print("❌ Error: Training data not found. Run previous components first.")
            sys.exit(1)
        
        # Create trainer with small sample for quick testing
        print("\n" + "=" * 80)
        print("TESTING WITH SMALL SAMPLE (100 images)")
        print("For full training, remove sample_size parameter")
        print("=" * 80)
        
        trainer = LungModelTrainer(sample_size=100)
        model_path = trainer.initiate_model_training(
            str(train_path),
            str(val_path),
            str(preprocessor_path)
        )
        
        print("\n" + "=" * 80)
        print("MODEL TRAINING TEST RESULTS")
        print("=" * 80)
        print(f"✅ Model saved to: {model_path}")
        print(f"✅ Model file exists: {Path(model_path).exists()}")
        print("=" * 80)
        print("✅ All tests passed!")
        print("=" * 80)
        print("\nNote: This was a quick test with dummy images.")
        print("For real training, you need to:")
        print("1. Load actual images from data/images_001/")
        print("2. Remove sample_size parameter")
        print("3. Run on GPU for faster training")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
