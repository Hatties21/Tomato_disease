#!/bin/bash
# Generate self-signed SSL certificates for development
# For production, use certificates from a trusted CA

CERT_DIR="$(dirname "$0")/../certs"
mkdir -p "$CERT_DIR"

echo "🔧 Generating self-signed SSL certificate for development..."

# Generate private key and certificate
openssl req -x509 -newkey rsa:4096 \
  -keyout "$CERT_DIR/server.key" \
  -out "$CERT_DIR/server.crt" \
  -days 365 \
  -nodes \
  -subj "/C=US/ST=State/L=City/O=CardiacRisk/CN=localhost"

if [ $? -eq 0 ]; then
  echo "✅ SSL certificate generated successfully"
  echo "   Certificate: $CERT_DIR/server.crt"
  echo "   Key: $CERT_DIR/server.key"
  echo ""
  echo "⚠️  WARNING: Self-signed certificates should only be used for development!"
  echo "   For production, obtain certificates from a trusted Certificate Authority."
else
  echo "❌ Failed to generate certificate"
  echo "   Make sure OpenSSL is installed: sudo apt-get install openssl"
  exit 1
fi
