"""
Monitoring API for Backend Integration

This script provides a command-line interface for the monitoring system
that can be called from the Node.js backend.

Usage:
    python monitoring_api.py calculate_metrics '{"predictions": [...], "date": "2026-01-27"}'
    python monitoring_api.py check_performance '{"predictions": [...]}'
    python monitoring_api.py calculate_trends '{"predictions": [...], "days": 7}'
    python monitoring_api.py get_alerts '{"days": 7}'
"""

import sys
import json
from datetime import datetime
import logging

from monitoring.metrics_calculator import MetricsCalculator
from monitoring.performance_monitor import PerformanceMonitor

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stderr)]
)
logger = logging.getLogger(__name__)


def calculate_metrics(data):
    """Calculate performance metrics"""
    try:
        predictions = data.get('predictions', [])
        date_str = data.get('date')
        days = data.get('days', 1)
        
        # Parse date if provided
        date = None
        if date_str:
            date = datetime.fromisoformat(date_str)
        
        # Convert MongoDB ObjectId strings to regular strings
        for pred in predictions:
            if '_id' in pred and isinstance(pred['_id'], dict):
                pred['_id'] = str(pred['_id'].get('$oid', ''))
            if 'timestamp' in pred and isinstance(pred['timestamp'], dict):
                pred['timestamp'] = datetime.fromisoformat(pred['timestamp'].get('$date', ''))
        
        calculator = MetricsCalculator()
        
        if days > 1:
            # Calculate trend metrics
            metrics = calculator.calculate_trend_metrics(predictions, days)
        else:
            # Calculate daily metrics
            metrics = calculator.calculate_daily_metrics(predictions, date)
        
        return metrics
        
    except Exception as e:
        logger.error(f"Error calculating metrics: {str(e)}")
        return {'error': str(e)}


def check_performance(data):
    """Check current performance status"""
    try:
        predictions = data.get('predictions', [])
        
        # Convert MongoDB ObjectId strings to regular strings
        for pred in predictions:
            if '_id' in pred and isinstance(pred['_id'], dict):
                pred['_id'] = str(pred['_id'].get('$oid', ''))
            if 'timestamp' in pred and isinstance(pred['timestamp'], dict):
                pred['timestamp'] = datetime.fromisoformat(pred['timestamp'].get('$date', ''))
        
        monitor = PerformanceMonitor()
        status = monitor.check_performance(predictions)
        
        return status
        
    except Exception as e:
        logger.error(f"Error checking performance: {str(e)}")
        return {'error': str(e)}


def calculate_trends(data):
    """Calculate performance trends"""
    try:
        predictions = data.get('predictions', [])
        days = data.get('days', 7)
        
        # Convert MongoDB ObjectId strings to regular strings
        for pred in predictions:
            if '_id' in pred and isinstance(pred['_id'], dict):
                pred['_id'] = str(pred['_id'].get('$oid', ''))
            if 'timestamp' in pred and isinstance(pred['timestamp'], dict):
                pred['timestamp'] = datetime.fromisoformat(pred['timestamp'].get('$date', ''))
        
        monitor = PerformanceMonitor()
        trends = monitor.monitor_trend(predictions, days)
        
        return trends
        
    except Exception as e:
        logger.error(f"Error calculating trends: {str(e)}")
        return {'error': str(e)}


def get_alerts(data):
    """Get alert summary"""
    try:
        days = data.get('days', 7)
        
        monitor = PerformanceMonitor()
        alerts = monitor.get_alert_summary(days)
        
        return alerts
        
    except Exception as e:
        logger.error(f"Error getting alerts: {str(e)}")
        return {'error': str(e)}


def main():
    """Main entry point"""
    if len(sys.argv) < 3:
        print(json.dumps({
            'error': 'Usage: python monitoring_api.py <command> <json_data>'
        }))
        sys.exit(1)
    
    command = sys.argv[1]
    data_str = sys.argv[2]
    
    try:
        data = json.loads(data_str)
    except json.JSONDecodeError as e:
        print(json.dumps({
            'error': f'Invalid JSON: {str(e)}'
        }))
        sys.exit(1)
    
    # Route to appropriate function
    if command == 'calculate_metrics':
        result = calculate_metrics(data)
    elif command == 'check_performance':
        result = check_performance(data)
    elif command == 'calculate_trends':
        result = calculate_trends(data)
    elif command == 'get_alerts':
        result = get_alerts(data)
    else:
        result = {'error': f'Unknown command: {command}'}
    
    # Output result as JSON
    print(json.dumps(result, default=str))


if __name__ == '__main__':
    main()
