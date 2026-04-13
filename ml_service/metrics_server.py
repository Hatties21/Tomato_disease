"""
Prometheus Metrics Server

Simple HTTP server to expose Prometheus metrics.
Validates: Requirements 18.2

Usage:
    python metrics_server.py

Endpoints:
    GET /metrics - Prometheus metrics endpoint
"""

from http.server import HTTPServer, BaseHTTPRequestHandler
import sys
import os

# Add ml_service to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from monitoring.prometheus_metrics import get_metrics


class MetricsHandler(BaseHTTPRequestHandler):
    """HTTP handler for metrics endpoint."""
    
    def do_GET(self):
        """Handle GET requests."""
        if self.path == '/metrics':
            # Get metrics
            metrics = get_metrics()
            metrics_data = metrics.get_metrics()
            
            # Send response
            self.send_response(200)
            self.send_header('Content-Type', 'text/plain; version=0.0.4')
            self.end_headers()
            self.wfile.write(metrics_data)
        elif self.path == '/health':
            # Health check
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(b'{"status": "healthy"}')
        else:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'Not Found')
    
    def log_message(self, format, *args):
        """Override to suppress default logging."""
        pass


def run_metrics_server(port: int = 9090):
    """
    Run metrics server.
    
    Args:
        port: Port to listen on (default: 9090)
    """
    server_address = ('', port)
    httpd = HTTPServer(server_address, MetricsHandler)
    
    print(f"✅ Metrics server started on port {port}")
    print(f"📊 Metrics endpoint: http://localhost:{port}/metrics")
    print(f"❤️  Health endpoint: http://localhost:{port}/health")
    
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n🛑 Metrics server stopped")
        httpd.shutdown()


if __name__ == '__main__':
    port = int(os.environ.get('METRICS_PORT', 9090))
    run_metrics_server(port)
