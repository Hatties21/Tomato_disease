/**
 * HTTPS and TLS Configuration Module
 * 
 * Implements HTTPS server setup with TLS 1.2+ for secure data transmission.
 * Validates: Requirements 19.2
 */

const https = require('https');
const http = require('http');
const fs = require('fs');
const path = require('path');

/**
 * HTTPS Configuration
 */
class HTTPSConfig {
  constructor(options = {}) {
    this.enableHTTPS = options.enableHTTPS !== false; // Default true
    this.certPath = options.certPath || process.env.SSL_CERT_PATH || path.join(__dirname, '../certs/server.crt');
    this.keyPath = options.keyPath || process.env.SSL_KEY_PATH || path.join(__dirname, '../certs/server.key');
    this.caPath = options.caPath || process.env.SSL_CA_PATH;
    this.httpsPort = options.httpsPort || process.env.HTTPS_PORT || 443;
    this.httpPort = options.httpPort || process.env.HTTP_PORT || 80;
    this.redirectHTTP = options.redirectHTTP !== false; // Default true
    
    // TLS options
    this.minVersion = options.minVersion || 'TLSv1.2';
    this.maxVersion = options.maxVersion || 'TLSv1.3';
    
    // Cipher suites (secure configurations)
    this.ciphers = options.ciphers || [
      'ECDHE-RSA-AES128-GCM-SHA256',
      'ECDHE-RSA-AES256-GCM-SHA384',
      'ECDHE-RSA-AES128-SHA256',
      'ECDHE-RSA-AES256-SHA384',
      'DHE-RSA-AES128-GCM-SHA256',
      'DHE-RSA-AES256-GCM-SHA384'
    ].join(':');
  }

  /**
   * Check if SSL certificates exist
   */
  certificatesExist() {
    try {
      return fs.existsSync(this.certPath) && fs.existsSync(this.keyPath);
    } catch (err) {
      return false;
    }
  }

  /**
   * Load SSL certificates
   */
  loadCertificates() {
    if (!this.certificatesExist()) {
      throw new Error(
        `SSL certificates not found. Expected:\n` +
        `  Certificate: ${this.certPath}\n` +
        `  Key: ${this.keyPath}\n` +
        `Please generate certificates or set SSL_CERT_PATH and SSL_KEY_PATH environment variables.`
      );
    }

    const credentials = {
      cert: fs.readFileSync(this.certPath),
      key: fs.readFileSync(this.keyPath),
      minVersion: this.minVersion,
      maxVersion: this.maxVersion,
      ciphers: this.ciphers,
      honorCipherOrder: true
    };

    // Load CA certificate if provided
    if (this.caPath && fs.existsSync(this.caPath)) {
      credentials.ca = fs.readFileSync(this.caPath);
    }

    return credentials;
  }

  /**
   * Create HTTPS server
   */
  createHTTPSServer(app) {
    if (!this.enableHTTPS) {
      console.log('⚠️  HTTPS disabled - using HTTP only (not recommended for production)');
      return http.createServer(app);
    }

    try {
      const credentials = this.loadCertificates();
      const httpsServer = https.createServer(credentials, app);
      
      console.log('✅ HTTPS server configured with TLS 1.2+');
      console.log(`   Certificate: ${this.certPath}`);
      console.log(`   Key: ${this.keyPath}`);
      console.log(`   Min TLS Version: ${this.minVersion}`);
      
      return httpsServer;
    } catch (err) {
      console.error('❌ Failed to create HTTPS server:', err.message);
      console.log('⚠️  Falling back to HTTP (not secure for production)');
      return http.createServer(app);
    }
  }

  /**
   * Create HTTP redirect server (redirects HTTP to HTTPS)
   */
  createHTTPRedirectServer() {
    if (!this.redirectHTTP || !this.enableHTTPS) {
      return null;
    }

    const redirectApp = (req, res) => {
      const host = req.headers.host.split(':')[0]; // Remove port
      const redirectUrl = `https://${host}:${this.httpsPort}${req.url}`;
      
      res.writeHead(301, { Location: redirectUrl });
      res.end();
    };

    const httpServer = http.createServer(redirectApp);
    
    console.log(`✅ HTTP redirect server configured (${this.httpPort} → ${this.httpsPort})`);
    
    return httpServer;
  }

  /**
   * Start servers (HTTPS and optional HTTP redirect)
   */
  startServers(app, callback) {
    // Create HTTPS server
    const httpsServer = this.createHTTPSServer(app);
    
    // Start HTTPS server
    httpsServer.listen(this.httpsPort, () => {
      console.log(`🚀 Server running on port ${this.httpsPort}`);
      console.log(`   Protocol: ${this.enableHTTPS ? 'HTTPS' : 'HTTP'}`);
      
      if (callback) callback(httpsServer);
    });

    // Create and start HTTP redirect server if enabled
    if (this.redirectHTTP && this.enableHTTPS) {
      const httpRedirectServer = this.createHTTPRedirectServer();
      
      if (httpRedirectServer) {
        httpRedirectServer.listen(this.httpPort, () => {
          console.log(`🔀 HTTP redirect server running on port ${this.httpPort}`);
        });
      }
    }

    return httpsServer;
  }

  /**
   * Generate self-signed certificate for development
   * (Requires openssl to be installed)
   */
  static generateSelfSignedCert(certDir = path.join(__dirname, '../certs')) {
    const { execSync } = require('child_process');
    
    // Create certs directory
    if (!fs.existsSync(certDir)) {
      fs.mkdirSync(certDir, { recursive: true });
    }

    const certPath = path.join(certDir, 'server.crt');
    const keyPath = path.join(certDir, 'server.key');

    // Check if certificates already exist
    if (fs.existsSync(certPath) && fs.existsSync(keyPath)) {
      console.log('✅ SSL certificates already exist');
      return { certPath, keyPath };
    }

    try {
      console.log('🔧 Generating self-signed SSL certificate...');
      
      // Generate self-signed certificate
      execSync(
        `openssl req -x509 -newkey rsa:4096 -keyout "${keyPath}" -out "${certPath}" ` +
        `-days 365 -nodes -subj "/C=US/ST=State/L=City/O=Organization/CN=localhost"`,
        { stdio: 'inherit' }
      );

      console.log('✅ Self-signed certificate generated');
      console.log(`   Certificate: ${certPath}`);
      console.log(`   Key: ${keyPath}`);
      console.log('⚠️  Note: Self-signed certificates should only be used for development');

      return { certPath, keyPath };
    } catch (err) {
      console.error('❌ Failed to generate certificate:', err.message);
      console.log('💡 Install OpenSSL or provide your own certificates');
      throw err;
    }
  }
}

/**
 * Middleware to enforce HTTPS
 */
function enforceHTTPS(req, res, next) {
  if (!req.secure && req.get('x-forwarded-proto') !== 'https') {
    const host = req.get('host').split(':')[0];
    const httpsPort = process.env.HTTPS_PORT || 443;
    const redirectUrl = `https://${host}:${httpsPort}${req.url}`;
    
    return res.redirect(301, redirectUrl);
  }
  next();
}

/**
 * Middleware to set security headers
 */
function securityHeaders(req, res, next) {
  // Strict Transport Security (HSTS)
  res.setHeader('Strict-Transport-Security', 'max-age=31536000; includeSubDomains');
  
  // Prevent MIME type sniffing
  res.setHeader('X-Content-Type-Options', 'nosniff');
  
  // XSS Protection
  res.setHeader('X-XSS-Protection', '1; mode=block');
  
  // Frame options
  res.setHeader('X-Frame-Options', 'DENY');
  
  // Content Security Policy
  res.setHeader('Content-Security-Policy', "default-src 'self'");
  
  next();
}

module.exports = {
  HTTPSConfig,
  enforceHTTPS,
  securityHeaders
};
