"""
Prometheus Metrics Module

Implements Prometheus metrics collection for ML service.
Validates: Requirements 18.2

Metrics:
- prediction_requests_total: Counter for total prediction requests
- prediction_errors_total: Counter for prediction errors
- inference_latency_seconds: Histogram for inference latency
- model_auc: Gauge for model AUC score
- branch_inference_latency_seconds: Histogram for branch inference latency
"""

from prometheus_client import Counter, Histogram, Gauge, CollectorRegistry, generate_latest
from typing import Optional
import time


class PrometheusMetrics:
    """
    Prometheus metrics collector for cardiac risk assessment service.
    """
    
    def __init__(self, registry: Optional[CollectorRegistry] = None):
        """
        Initialize Prometheus metrics.
        
        Args:
            registry: Prometheus registry (creates new if None)
        """
        self.registry = registry or CollectorRegistry()
        
        # Counter: Total prediction requests
        self.prediction_requests_total = Counter(
            'prediction_requests_total',
            'Total number of prediction requests',
            ['fusion_mode', 'modalities_count'],
            registry=self.registry
        )
        
        # Counter: Total prediction errors
        self.prediction_errors_total = Counter(
            'prediction_errors_total',
            'Total number of prediction errors',
            ['error_type'],
            registry=self.registry
        )
        
        # Histogram: Inference latency
        self.inference_latency_seconds = Histogram(
            'inference_latency_seconds',
            'Inference latency in seconds',
            ['fusion_mode'],
            buckets=(0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0),
            registry=self.registry
        )
        
        # Histogram: Branch inference latency
        self.branch_inference_latency_seconds = Histogram(
            'branch_inference_latency_seconds',
            'Branch inference latency in seconds',
            ['branch_name'],
            buckets=(0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0),
            registry=self.registry
        )
        
        # Gauge: Model AUC
        self.model_auc = Gauge(
            'model_auc',
            'Model AUC score',
            ['model_name'],
            registry=self.registry
        )
        
        # Gauge: Active requests
        self.active_requests = Gauge(
            'active_requests',
            'Number of active prediction requests',
            registry=self.registry
        )
        
        # Counter: Modality usage
        self.modality_usage_total = Counter(
            'modality_usage_total',
            'Total usage count per modality',
            ['modality'],
            registry=self.registry
        )
        
        # Histogram: Risk score distribution
        self.risk_score_distribution = Histogram(
            'risk_score_distribution',
            'Distribution of predicted risk scores',
            buckets=(0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100),
            registry=self.registry
        )
        
        # Counter: Risk category distribution
        self.risk_category_total = Counter(
            'risk_category_total',
            'Total predictions per risk category',
            ['risk_category'],
            registry=self.registry
        )
    
    def record_prediction_request(
        self,
        fusion_mode: str,
        modalities_count: int
    ) -> None:
        """
        Record a prediction request.
        
        Args:
            fusion_mode: Fusion mode used
            modalities_count: Number of modalities used
        """
        self.prediction_requests_total.labels(
            fusion_mode=fusion_mode,
            modalities_count=str(modalities_count)
        ).inc()
    
    def record_prediction_error(self, error_type: str) -> None:
        """
        Record a prediction error.
        
        Args:
            error_type: Type of error
        """
        self.prediction_errors_total.labels(error_type=error_type).inc()
    
    def record_inference_latency(
        self,
        fusion_mode: str,
        latency_seconds: float
    ) -> None:
        """
        Record inference latency.
        
        Args:
            fusion_mode: Fusion mode used
            latency_seconds: Latency in seconds
        """
        self.inference_latency_seconds.labels(fusion_mode=fusion_mode).observe(latency_seconds)
    
    def record_branch_inference_latency(
        self,
        branch_name: str,
        latency_seconds: float
    ) -> None:
        """
        Record branch inference latency.
        
        Args:
            branch_name: Name of branch (xray/tabular/ecg)
            latency_seconds: Latency in seconds
        """
        self.branch_inference_latency_seconds.labels(branch_name=branch_name).observe(latency_seconds)
    
    def set_model_auc(self, model_name: str, auc: float) -> None:
        """
        Set model AUC score.
        
        Args:
            model_name: Name of model
            auc: AUC score
        """
        self.model_auc.labels(model_name=model_name).set(auc)
    
    def increment_active_requests(self) -> None:
        """Increment active requests counter."""
        self.active_requests.inc()
    
    def decrement_active_requests(self) -> None:
        """Decrement active requests counter."""
        self.active_requests.dec()
    
    def record_modality_usage(self, modality: str) -> None:
        """
        Record modality usage.
        
        Args:
            modality: Modality name (xray/tabular/ecg)
        """
        self.modality_usage_total.labels(modality=modality).inc()
    
    def record_risk_score(self, risk_score: float) -> None:
        """
        Record risk score for distribution tracking.
        
        Args:
            risk_score: Risk score (0-100)
        """
        self.risk_score_distribution.observe(risk_score)
    
    def record_risk_category(self, risk_category: str) -> None:
        """
        Record risk category.
        
        Args:
            risk_category: Risk category (Low/Medium/High/Critical)
        """
        self.risk_category_total.labels(risk_category=risk_category).inc()
    
    def get_metrics(self) -> bytes:
        """
        Get metrics in Prometheus format.
        
        Returns:
            Metrics as bytes
        """
        return generate_latest(self.registry)


class MetricsTimer:
    """
    Context manager for timing operations and recording to Prometheus.
    """
    
    def __init__(
        self,
        metrics: PrometheusMetrics,
        metric_type: str,
        **labels
    ):
        """
        Initialize metrics timer.
        
        Args:
            metrics: PrometheusMetrics instance
            metric_type: Type of metric ('inference' or 'branch')
            **labels: Labels for the metric
        """
        self.metrics = metrics
        self.metric_type = metric_type
        self.labels = labels
        self.start_time = None
    
    def __enter__(self):
        """Start timer."""
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Stop timer and record metric."""
        if self.start_time is not None:
            elapsed = time.time() - self.start_time
            
            if self.metric_type == 'inference':
                self.metrics.record_inference_latency(
                    fusion_mode=self.labels.get('fusion_mode', 'unknown'),
                    latency_seconds=elapsed
                )
            elif self.metric_type == 'branch':
                self.metrics.record_branch_inference_latency(
                    branch_name=self.labels.get('branch_name', 'unknown'),
                    latency_seconds=elapsed
                )


# Global metrics instance
_global_metrics: Optional[PrometheusMetrics] = None


def get_metrics() -> PrometheusMetrics:
    """
    Get global metrics instance.
    
    Returns:
        PrometheusMetrics instance
    """
    global _global_metrics
    
    if _global_metrics is None:
        _global_metrics = PrometheusMetrics()
    
    return _global_metrics


# Example usage
if __name__ == "__main__":
    # Initialize metrics
    metrics = get_metrics()
    
    # Record prediction request
    metrics.record_prediction_request(
        fusion_mode="late_fusion",
        modalities_count=3
    )
    
    # Record inference latency
    with MetricsTimer(metrics, 'inference', fusion_mode='late_fusion'):
        time.sleep(0.5)  # Simulate inference
    
    # Record branch latency
    with MetricsTimer(metrics, 'branch', branch_name='xray'):
        time.sleep(0.2)  # Simulate branch inference
    
    # Set model AUC
    metrics.set_model_auc('xray_branch', 0.92)
    metrics.set_model_auc('tabular_branch', 0.88)
    metrics.set_model_auc('ecg_branch', 0.90)
    
    # Record risk score and category
    metrics.record_risk_score(65.5)
    metrics.record_risk_category('High')
    
    # Get metrics
    print("Prometheus metrics:")
    print(metrics.get_metrics().decode('utf-8'))
