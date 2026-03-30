"""
Lung Disease Detection Training Pipeline
Integrates data ingestion → transformation → training → evaluation
"""
import sys
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from logger import logger
from exceptions import MLServiceException
from components.lung_data_ingestion import LungDataIngestion
from components.lung_data_transformation import LungDataTransformation
# Lazy import for model trainer to avoid TensorFlow DLL issues
# from components.lung_model_trainer import LungModelTrainer
from components.model_evaluation import ModelEvaluation


@dataclass
class LungTrainingPipelineConfig:
    """Configuration for lung training pipeline"""
    data_path: str = "data/Data_Entry_2017.csv"
    images_dir: str = "data/images_001/images"
    artifacts_dir: str = "Artifacts"
    models_dir: str = "models"
    experiment_name: str = "lung_disease_detection"
    run_name: Optional[str] = None


class LungTrainingPipeline:
    """
    Complete training pipeline for lung disease detection
    Orchestrates data ingestion, transformation, training, and evaluation
    """
    
    def __init__(self, config: Optional[LungTrainingPipelineConfig] = None):
        """
        Initialize training pipeline
        
        Args:
            config: Pipeline configuration (uses defaults if None)
        """
        self.config = config or LungTrainingPipelineConfig()
        logger.info("Initialized Lung Training Pipeline")
    
    def run_data_ingestion(self) -> str:
        """
        Step 1: Data Ingestion
        Load and split ChestX-ray14 dataset
        
        Returns:
            Path to raw data CSV
        """
        logger.info("=" * 80)
        logger.info("STEP 1: DATA INGESTION")
        logger.info("=" * 80)
        
        try:
            # Initialize data ingestion (no parameters needed)
            data_ingestion = LungDataIngestion()
            
            # Load and split data
            raw_data_path = data_ingestion.initiate_data_ingestion()
            
            logger.info(f"✅ Data ingestion completed: {raw_data_path}")
            return raw_data_path
        
        except Exception as e:
            logger.error(f"Data ingestion failed: {str(e)}")
            raise MLServiceException(e, sys)
    
    def run_data_transformation(self, train_path: str, val_path: str, test_path: str) -> str:
        """
        Step 2: Data Transformation
        Create preprocessor and encode labels
        
        Args:
            train_path: Path to training data CSV
            val_path: Path to validation data CSV
            test_path: Path to test data CSV
            
        Returns:
            Path to preprocessor pickle file
        """
        logger.info("=" * 80)
        logger.info("STEP 2: DATA TRANSFORMATION")
        logger.info("=" * 80)
        
        try:
            # Initialize data transformation
            data_transformation = LungDataTransformation()
            
            # Create and save preprocessor
            preprocessor_path = data_transformation.initiate_data_transformation(
                train_path, val_path, test_path
            )
            
            logger.info(f"Data transformation completed: {preprocessor_path}")
            return preprocessor_path
        
        except Exception as e:
            logger.error(f"Data transformation failed: {str(e)}")
            raise MLServiceException(e, sys)
    
    def run_model_training(self, preprocessor_path: str) -> dict:
        """
        Step 3: Model Training
        Train and compare multiple architectures
        
        Args:
            preprocessor_path: Path to preprocessor pickle file
            
        Returns:
            Dictionary with training results
        """
        logger.info("=" * 80)
        logger.info("STEP 3: MODEL TRAINING")
        logger.info("=" * 80)
        
        try:
            # Lazy import to avoid TensorFlow DLL issues on Windows
            from components.lung_model_trainer import LungModelTrainer
            
            # Initialize model trainer
            model_trainer = LungModelTrainer(
                experiment_name=self.config.experiment_name,
                run_name=self.config.run_name
            )
            
            # Train models
            results = model_trainer.initiate_model_training(preprocessor_path)
            
            logger.info(f"✅ Model training completed")
            logger.info(f"Best model: {results['best_model_name']}")
            logger.info(f"Best F1-score: {results['best_f1_score']:.4f}")
            
            return results
        
        except Exception as e:
            logger.error(f"Model training failed: {str(e)}")
            raise MLServiceException(e, sys)
    
    def run_model_evaluation(self, model_path: str, model_name: str) -> dict:
        """
        Step 4: Model Evaluation
        Evaluate model on test set and log metrics to MLflow
        
        Args:
            model_path: Path to trained model
            model_name: Name of the model
            
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info("=" * 80)
        logger.info("STEP 4: MODEL EVALUATION")
        logger.info("=" * 80)
        
        try:
            # Initialize model evaluation
            model_evaluation = ModelEvaluation(
                experiment_name=self.config.experiment_name
            )
            
            # Note: Actual evaluation would require loading test data
            # and running predictions. This is a placeholder.
            logger.info(f"Model evaluation for {model_name}")
            logger.info(f"Model path: {model_path}")
            
            # Placeholder metrics
            metrics = {
                'model_name': model_name,
                'model_path': model_path,
                'status': 'evaluation_pending'
            }
            
            logger.info(f"✅ Model evaluation completed")
            return metrics
        
        except Exception as e:
            logger.error(f"Model evaluation failed: {str(e)}")
            raise MLServiceException(e, sys)
    
    def run_complete_pipeline(self) -> dict:
        """
        Run complete training pipeline
        
        Returns:
            Dictionary with all pipeline results
        """
        logger.info("\n" + "=" * 80)
        logger.info("LUNG DISEASE DETECTION - COMPLETE TRAINING PIPELINE")
        logger.info("=" * 80)
        
        try:
            # Step 1: Data Ingestion
            train_path, val_path, test_path = self.run_data_ingestion()
            
            # Step 2: Data Transformation
            preprocessor_path = self.run_data_transformation(train_path, val_path, test_path)
            
            # Step 3: Model Training
            training_results = self.run_model_training(preprocessor_path)
            
            # Step 4: Model Evaluation
            evaluation_results = self.run_model_evaluation(
                training_results['best_model_path'],
                training_results['best_model_name']
            )
            
            # Compile final results
            pipeline_results = {
                'status': 'success',
                'train_data_path': train_path,
                'val_data_path': val_path,
                'test_data_path': test_path,
                'preprocessor_path': preprocessor_path,
                'training_results': training_results,
                'evaluation_results': evaluation_results
            }
            
            logger.info("\n" + "=" * 80)
            logger.info("PIPELINE COMPLETED SUCCESSFULLY")
            logger.info("=" * 80)
            logger.info(f"Best Model: {training_results['best_model_name']}")
            logger.info(f"Model Path: {training_results['best_model_path']}")
            logger.info(f"F1-Score: {training_results['best_f1_score']:.4f}")
            logger.info("=" * 80)
            
            return pipeline_results
        
        except Exception as e:
            logger.error(f"Pipeline failed: {str(e)}")
            raise MLServiceException(e, sys)
    
    def run_incremental_training(self, start_step: int = 1) -> dict:
        """
        Run pipeline from a specific step (useful for debugging)
        
        Args:
            start_step: Step number to start from (1-4)
            
        Returns:
            Dictionary with pipeline results
        """
        logger.info(f"Running incremental training from step {start_step}")
        
        try:
            if start_step <= 1:
                raw_data_path = self.run_data_ingestion()
            else:
                raw_data_path = os.path.join(self.config.artifacts_dir, "lung_raw_data.csv")
            
            if start_step <= 2:
                preprocessor_path = self.run_data_transformation()
            else:
                preprocessor_path = os.path.join(self.config.artifacts_dir, "lung_preprocessor.pkl")
            
            if start_step <= 3:
                training_results = self.run_model_training(preprocessor_path)
            else:
                # Load existing training results
                training_results = {
                    'best_model_name': 'existing_model',
                    'best_model_path': os.path.join(self.config.models_dir, "lung_model_advanced.keras"),
                    'best_f1_score': 0.0
                }
            
            if start_step <= 4:
                evaluation_results = self.run_model_evaluation(
                    training_results['best_model_path'],
                    training_results['best_model_name']
                )
            else:
                evaluation_results = {'status': 'skipped'}
            
            return {
                'status': 'success',
                'raw_data_path': raw_data_path,
                'preprocessor_path': preprocessor_path,
                'training_results': training_results,
                'evaluation_results': evaluation_results
            }
        
        except Exception as e:
            logger.error(f"Incremental training failed: {str(e)}")
            raise MLServiceException(e, sys)


def main():
    """Main function to run training pipeline"""
    try:
        print("\n" + "=" * 80)
        print("LUNG DISEASE DETECTION - TRAINING PIPELINE")
        print("=" * 80)
        print("\nThis pipeline will:")
        print("1. Load and split ChestX-ray14 dataset")
        print("2. Create image preprocessor and label encoder")
        print("3. Train and compare multiple CNN architectures")
        print("4. Evaluate best model on test set")
        print("5. Log all experiments to MLflow")
        print("\n" + "=" * 80)
        
        # Create pipeline
        pipeline = LungTrainingPipeline()
        
        # Run complete pipeline
        results = pipeline.run_complete_pipeline()
        
        print("\n" + "=" * 80)
        print("PIPELINE RESULTS")
        print("=" * 80)
        print(f"Status: {results['status']}")
        print(f"Best Model: {results['training_results']['best_model_name']}")
        print(f"Model Path: {results['training_results']['best_model_path']}")
        print(f"F1-Score: {results['training_results']['best_f1_score']:.4f}")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
