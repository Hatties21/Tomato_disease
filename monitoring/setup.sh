#!/bin/bash
# Setup script for monitoring and logging infrastructure
# Validates: Requirements 18.1, 18.2, 18.3, 18.4, 18.5

set -e

echo "🚀 Setting up Monitoring and Logging Infrastructure"
echo "=================================================="

# Check prerequisites
echo ""
echo "📋 Checking prerequisites..."

# Check Docker
if ! command -v docker &> /dev/null; then
    echo "❌ Docker is not installed. Please install Docker first."
    exit 1
fi
echo "✅ Docker found"

# Check Docker Compose
if ! command -v docker-compose &> /dev/null; then
    echo "❌ Docker Compose is not installed. Please install Docker Compose first."
    exit 1
fi
echo "✅ Docker Compose found"

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3 first."
    exit 1
fi
echo "✅ Python 3 found"

# Check Node.js
if ! command -v node &> /dev/null; then
    echo "❌ Node.js is not installed. Please install Node.js first."
    exit 1
fi
echo "✅ Node.js found"

# Install Python dependencies
echo ""
echo "📦 Installing Python dependencies..."
cd ../ml_service
pip install structlog prometheus-client
echo "✅ Python dependencies installed"

# Install Node.js dependencies
echo ""
echo "📦 Installing Node.js dependencies..."
cd ../backend
npm install winston prom-client
echo "✅ Node.js dependencies installed"

# Create logs directory
echo ""
echo "📁 Creating logs directory..."
cd ..
mkdir -p logs
echo "✅ Logs directory created"

# Start monitoring stack
echo ""
echo "🐳 Starting monitoring stack..."
cd monitoring
docker-compose up -d
echo "✅ Monitoring stack started"

# Wait for services to be ready
echo ""
echo "⏳ Waiting for services to be ready..."
sleep 10

# Check service status
echo ""
echo "🔍 Checking service status..."

# Check Prometheus
if curl -s http://localhost:9091/-/healthy > /dev/null; then
    echo "✅ Prometheus is healthy (http://localhost:9091)"
else
    echo "⚠️  Prometheus may not be ready yet"
fi

# Check Grafana
if curl -s http://localhost:3001/api/health > /dev/null; then
    echo "✅ Grafana is healthy (http://localhost:3001)"
else
    echo "⚠️  Grafana may not be ready yet"
fi

# Check Alertmanager
if curl -s http://localhost:9093/-/healthy > /dev/null; then
    echo "✅ Alertmanager is healthy (http://localhost:9093)"
else
    echo "⚠️  Alertmanager may not be ready yet"
fi

# Check Node Exporter
if curl -s http://localhost:9100/metrics > /dev/null; then
    echo "✅ Node Exporter is healthy (http://localhost:9100)"
else
    echo "⚠️  Node Exporter may not be ready yet"
fi

# Print summary
echo ""
echo "=================================================="
echo "✅ Monitoring and Logging Setup Complete!"
echo "=================================================="
echo ""
echo "📊 Access Points:"
echo "  - Prometheus:    http://localhost:9091"
echo "  - Grafana:       http://localhost:3001 (admin/admin)"
echo "  - Alertmanager:  http://localhost:9093"
echo "  - Node Exporter: http://localhost:9100"
echo ""
echo "📝 Next Steps:"
echo "  1. Import Grafana dashboard from grafana/tomato_disease_dashboard.json"
echo "  2. Configure Alertmanager email settings in alertmanager/alertmanager.yml"
echo "  3. Start ML service metrics server: python ml_service/metrics_server.py"
echo "  4. Add metrics endpoint to backend server.js"
echo ""
echo "📖 Documentation: monitoring/README.md"
echo ""
