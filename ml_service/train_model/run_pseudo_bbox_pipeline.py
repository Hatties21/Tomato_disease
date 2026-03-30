"""
Complete pipeline for generating pseudo bounding boxes and preparing YOLO dataset.
This script orchestrates the entire process from masks to YOLO-ready dataset.
"""

import logging
import sys
from pathlib import Path
import argparse

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from generate_pseudo_bboxes_from_masks import PseudoBBoxGenerator
from convert_to_yolo_format import YOLOFormatConverter
from validate_pseudo_bboxes import BBoxValidator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('pseudo_bbox_pipeline.log')
    ]
)
logger = logging.getLogger(__name__)


class PseudoBBoxPipeline:
    """Complete pipeline for pseudo bounding box generation."""
    
    def __init__(self, config: dict):
        """
        Initialize pipeline with configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.bbox_csv = Path(config['output_csv'])
    
    def step1_generate_bboxes(self):
        """Step 1: Generate pseudo bounding boxes from masks."""
        logger.info("=" * 80)
        logger.info("STEP 1: GENERATING PSEUDO BOUNDING BOXES FROM MASKS")
        logger.info("=" * 80)
        
        generator = PseudoBBoxGenerator(
            masks_dir=self.config['masks_dir'],
            images_dir=self.config['images_dir'],
            output_csv=self.config['output_csv'],
            min_area=self.config.get('min_area', 1000),
            merge_threshold=self.config.get('merge_threshold', 0.3),
            padding=self.config.get('padding', 10)
        )
        
        df = generator.generate_all()
        
        if df.empty:
            logger.error("Failed to generate bounding boxes")
            return False
        
        logger.info(f"✓ Successfully generated {len(df)} bounding boxes")
        return True
    
    def step2_validate_bboxes(self):
        """Step 2: Validate generated bounding boxes."""
        logger.info("=" * 80)
        logger.info("STEP 2: VALIDATING BOUNDING BOXES")
        logger.info("=" * 80)
        
        if not self.bbox_csv.exists():
            logger.error(f"Bounding box CSV not found: {self.bbox_csv}")
            return False
        
        validator = BBoxValidator(
            bbox_csv=str(self.bbox_csv),
            images_dir=self.config['images_dir'],
            output_dir=self.config.get('validation_dir', 'data/dl/validation_samples')
        )
        
        # Compute statistics
        validator.compute_statistics()
        
        # Visualize samples
        n_samples = self.config.get('validation_samples', 20)
        validator.validate_random_samples(n_samples=n_samples)
        
        logger.info(f"✓ Validation complete. Check samples in {validator.output_dir}")
        return True
    
    def step3_convert_to_yolo(self):
        """Step 3: Convert to YOLO format."""
        logger.info("=" * 80)
        logger.info("STEP 3: CONVERTING TO YOLO FORMAT")
        logger.info("=" * 80)
        
        if not self.bbox_csv.exists():
            logger.error(f"Bounding box CSV not found: {self.bbox_csv}")
            return False
        
        converter = YOLOFormatConverter(
            bbox_csv=str(self.bbox_csv),
            images_dir=self.config['images_dir'],
            output_dir=self.config['yolo_output_dir'],
            train_ratio=self.config.get('train_ratio', 0.7),
            val_ratio=self.config.get('val_ratio', 0.15),
            test_ratio=self.config.get('test_ratio', 0.15),
            class_name=self.config.get('class_name', 'lung'),
            copy_images=self.config.get('copy_images', True)
        )
        
        converter.convert()
        
        logger.info(f"✓ YOLO dataset created at {converter.output_dir}")
        return True
    
    def run(self, skip_steps: list = None):
        """
        Run the complete pipeline.
        
        Args:
            skip_steps: List of step numbers to skip (e.g., [1, 2])
        """
        skip_steps = skip_steps or []
        
        logger.info("=" * 80)
        logger.info("PSEUDO BOUNDING BOX PIPELINE")
        logger.info("=" * 80)
        logger.info(f"Configuration:")
        for key, value in self.config.items():
            logger.info(f"  {key}: {value}")
        logger.info("=" * 80)
        
        steps = [
            (1, "Generate Bounding Boxes", self.step1_generate_bboxes),
            (2, "Validate Bounding Boxes", self.step2_validate_bboxes),
            (3, "Convert to YOLO Format", self.step3_convert_to_yolo)
        ]
        
        for step_num, step_name, step_func in steps:
            if step_num in skip_steps:
                logger.info(f"\nSkipping Step {step_num}: {step_name}")
                continue
            
            logger.info(f"\n{'=' * 80}")
            logger.info(f"Starting Step {step_num}: {step_name}")
            logger.info(f"{'=' * 80}")
            
            try:
                success = step_func()
                if not success:
                    logger.error(f"Step {step_num} failed. Stopping pipeline.")
                    return False
            except Exception as e:
                logger.error(f"Error in Step {step_num}: {e}", exc_info=True)
                return False
        
        logger.info("\n" + "=" * 80)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info("=" * 80)
        logger.info(f"\nYOLO dataset ready at: {self.config['yolo_output_dir']}")
        logger.info(f"You can now train YOLOv8 using: {self.config['yolo_output_dir']}/data.yaml")
        
        return True


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Complete pipeline for pseudo bounding box generation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run complete pipeline
  python run_pseudo_bbox_pipeline.py
  
  # Skip validation step
  python run_pseudo_bbox_pipeline.py --skip-steps 2
  
  # Custom configuration
  python run_pseudo_bbox_pipeline.py --masks-dir data/masks --output-dir data/yolo
        """
    )
    
    parser.add_argument('--masks-dir', type=str, default='data/dl/Training/Masks',
                       help='Directory containing mask images')
    parser.add_argument('--images-dir', type=str, default='data/dl/Training/Images',
                       help='Directory containing original images')
    parser.add_argument('--output-csv', type=str, default='data/dl/pseudo_bboxes.csv',
                       help='Output CSV file for bounding boxes')
    parser.add_argument('--yolo-output-dir', type=str, default='data/dl/yolo_dataset',
                       help='Output directory for YOLO dataset')
    parser.add_argument('--validation-dir', type=str, default='data/dl/validation_samples',
                       help='Directory for validation visualizations')
    
    # Generation parameters
    parser.add_argument('--min-area', type=int, default=1000,
                       help='Minimum contour area (pixels)')
    parser.add_argument('--merge-threshold', type=float, default=0.3,
                       help='IoU threshold for merging boxes')
    parser.add_argument('--padding', type=int, default=10,
                       help='Padding around boxes (pixels)')
    
    # Split ratios
    parser.add_argument('--train-ratio', type=float, default=0.7,
                       help='Training data ratio')
    parser.add_argument('--val-ratio', type=float, default=0.15,
                       help='Validation data ratio')
    parser.add_argument('--test-ratio', type=float, default=0.15,
                       help='Test data ratio')
    
    # Other options
    parser.add_argument('--class-name', type=str, default='lung',
                       help='Class name for YOLO')
    parser.add_argument('--validation-samples', type=int, default=20,
                       help='Number of samples to visualize')
    parser.add_argument('--no-copy', action='store_true',
                       help='Create symlinks instead of copying images')
    parser.add_argument('--skip-steps', type=int, nargs='+',
                       help='Steps to skip (e.g., --skip-steps 2 3)')
    
    args = parser.parse_args()
    
    # Build configuration
    config = {
        'masks_dir': args.masks_dir,
        'images_dir': args.images_dir,
        'output_csv': args.output_csv,
        'yolo_output_dir': args.yolo_output_dir,
        'validation_dir': args.validation_dir,
        'min_area': args.min_area,
        'merge_threshold': args.merge_threshold,
        'padding': args.padding,
        'train_ratio': args.train_ratio,
        'val_ratio': args.val_ratio,
        'test_ratio': args.test_ratio,
        'class_name': args.class_name,
        'validation_samples': args.validation_samples,
        'copy_images': not args.no_copy
    }
    
    # Run pipeline
    pipeline = PseudoBBoxPipeline(config)
    success = pipeline.run(skip_steps=args.skip_steps)
    
    if success:
        logger.info("\n✓ All steps completed successfully!")
        sys.exit(0)
    else:
        logger.error("\n✗ Pipeline failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
