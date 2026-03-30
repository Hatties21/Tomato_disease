"""
Performance Profiler for X-ray Lung Detection Pipeline

This module provides profiling tools to identify bottlenecks and optimize inference speed.
Requirements: 11.1, 11.2
"""

import time
import cProfile
import pstats
import io
from functools import wraps
from typing import Dict, List, Callable
import numpy as np


class PerformanceProfiler:
    """Profile and optimize pipeline performance"""
    
    def __init__(self):
        self.timings = {}
        self.call_counts = {}
    
    def profile_function(self, func: Callable) -> Callable:
        """Decorator to profile function execution time"""
        @wraps(func)
        def wrapper(*args, **kwargs):
            start = time.time()
            result = func(*args, **kwargs)
            elapsed = (time.time() - start) * 1000  # Convert to ms
            
            func_name = func.__name__
            if func_name not in self.timings:
                self.timings[func_name] = []
                self.call_counts[func_name] = 0
            
            self.timings[func_name].append(elapsed)
            self.call_counts[func_name] += 1
            
            return result
        return wrapper
    
    def get_report(self) -> Dict:
        """Get performance report"""
        report = {}
        
        for func_name, times in self.timings.items():
            report[func_name] = {
                'calls': self.call_counts[func_name],
                'total_ms': sum(times),
                'avg_ms': np.mean(times),
                'min_ms': min(times),
                'max_ms': max(times),
                'std_ms': np.std(times)
            }
        
        return report
    
    def print_report(self):
        """Print formatted performance report"""
        report = self.get_report()
        
        print("\n" + "="*80)
        print("PERFORMANCE PROFILING REPORT")
        print("="*80)
        
        # Sort by total time
        sorted_funcs = sorted(report.items(), key=lambda x: x[1]['total_ms'], reverse=True)
        
        print(f"\n{'Function':<40} {'Calls':<8} {'Total(ms)':<12} {'Avg(ms)':<12} {'Min(ms)':<12} {'Max(ms)':<12}")
        print("-"*80)
        
        for func_name, stats in sorted_funcs:
            print(f"{func_name:<40} {stats['calls']:<8} {stats['total_ms']:<12.2f} "
                  f"{stats['avg_ms']:<12.2f} {stats['min_ms']:<12.2f} {stats['max_ms']:<12.2f}")
        
        print("="*80 + "\n")
    
    def reset(self):
        """Reset profiling data"""
        self.timings = {}
        self.call_counts = {}


def profile_pipeline(pipeline, image_path: str, iterations: int = 10) -> Dict:
    """
    Profile complete pipeline performance
    
    Args:
        pipeline: LungPredictionPipeline instance
        image_path: Path to test image
        iterations: Number of iterations to run
        
    Returns:
        Performance statistics
    """
    print(f"\nProfiling pipeline with {iterations} iterations...")
    
    times = {
        'total': [],
        'preprocessing': [],
        'inference': [],
        'postprocessing': [],
        'gradcam': [],
        'triage': []
    }
    
    for i in range(iterations):
        result = pipeline.predict_complete(image_path)
        
        times['total'].append(result.total_time_ms)
        times['preprocessing'].append(result.preprocessing_time_ms)
        times['inference'].append(result.inference_time_ms)
        times['postprocessing'].append(result.postprocessing_time_ms)
    
    # Calculate statistics
    stats = {}
    for key, values in times.items():
        if values:
            stats[key] = {
                'avg_ms': np.mean(values),
                'min_ms': min(values),
                'max_ms': max(values),
                'std_ms': np.std(values)
            }
    
    return stats


def print_optimization_recommendations(stats: Dict):
    """Print optimization recommendations based on profiling results"""
    print("\n" + "="*80)
    print("OPTIMIZATION RECOMMENDATIONS")
    print("="*80 + "\n")
    
    total_avg = stats.get('total', {}).get('avg_ms', 0)
    
    if total_avg > 5000:  # > 5 seconds
        print("⚠️  WARNING: Total inference time exceeds 5 seconds on GPU target")
        print("   Recommendations:")
        print("   - Consider using TensorRT for model optimization")
        print("   - Use ONNX runtime for faster inference")
        print("   - Reduce image resolution if acceptable")
    
    if total_avg > 15000:  # > 15 seconds
        print("⚠️  CRITICAL: Total inference time exceeds 15 seconds on CPU target")
    
    # Check preprocessing time
    preprocess_avg = stats.get('preprocessing', {}).get('avg_ms', 0)
    if preprocess_avg > 1000:
        print("\n📊 Preprocessing bottleneck detected:")
        print("   - Consider GPU-accelerated CLAHE")
        print("   - Cache preprocessed images for repeated requests")
        print("   - Use OpenCV with optimized builds")
    
    # Check inference time
    inference_avg = stats.get('inference', {}).get('avg_ms', 0)
    if inference_avg > 3000:
        print("\n🔥 Inference bottleneck detected:")
        print("   - Use model quantization (INT8)")
        print("   - Enable TensorRT optimization")
        print("   - Consider smaller model architecture")
    
    print("\n" + "="*80 + "\n")


# Optimization utilities
class ImageCache:
    """Simple LRU cache for preprocessed images"""
    
    def __init__(self, max_size: int = 100):
        self.cache = {}
        self.access_order = []
        self.max_size = max_size
    
    def get(self, key: str):
        """Get cached item"""
        if key in self.cache:
            # Update access order
            self.access_order.remove(key)
            self.access_order.append(key)
            return self.cache[key]
        return None
    
    def put(self, key: str, value):
        """Put item in cache"""
        if key in self.cache:
            self.access_order.remove(key)
        elif len(self.cache) >= self.max_size:
            # Remove least recently used
            lru_key = self.access_order.pop(0)
            del self.cache[lru_key]
        
        self.cache[key] = value
        self.access_order.append(key)
    
    def clear(self):
        """Clear cache"""
        self.cache = {}
        self.access_order = []


if __name__ == "__main__":
    print("Performance Profiler Module")
    print("Use this module to profile and optimize pipeline performance")
