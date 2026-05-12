/**
 * Health Check Routes
 * 
 * Implements health check endpoints for monitoring.
 * Validates: Requirements 18.4
 * 
 * Endpoints:
 * - GET /health - Basic health check
 * - GET /health/ml - ML service health check
 * - GET /health/detailed - Detailed system health
 */

const express = require('express');
const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');
const os = require('os');

const router = express.Router();

/**
 * Basic health check
 * Returns simple status indicating server is running
 */
router.get('/health', (req, res) => {
  res.json({
    status: 'healthy',
    service: 'cardiac-risk-backend',
    timestamp: new Date().toISOString(),
    uptime: process.uptime(),
  });
});

/**
 * ML service health check
 * Calls Python ML service to check if models are loaded
 */
router.get('/health/ml', async (req, res) => {
  try {
    const startTime = Date.now();
    
    // Call Python ML service health check
    const healthCheck = await callMLServiceHealth();
    
    const responseTime = Date.now() - startTime;
    
    res.json({
      status: healthCheck.status || 'unknown',
      ml_service: healthCheck,
      response_time_ms: responseTime,
      timestamp: new Date().toISOString(),
    });
  } catch (error) {
    res.status(503).json({
      status: 'unhealthy',
      error: error.message,
      timestamp: new Date().toISOString(),
    });
  }
});

/**
 * Detailed health check
 * Returns comprehensive system health information
 */
router.get('/health/detailed', async (req, res) => {
  try {
    const startTime = Date.now();
    
    // Check ML service
    let mlServiceHealth = { status: 'unknown' };
    try {
      mlServiceHealth = await callMLServiceHealth();
    } catch (error) {
      mlServiceHealth = {
        status: 'unhealthy',
        error: error.message,
      };
    }
    
    // Check disk space
    const diskSpace = checkDiskSpace();
    
    // Check memory usage
    const memoryUsage = {
      total_mb: Math.round(os.totalmem() / 1024 / 1024),
      free_mb: Math.round(os.freemem() / 1024 / 1024),
      used_mb: Math.round((os.totalmem() - os.freemem()) / 1024 / 1024),
      usage_percent: Math.round(((os.totalmem() - os.freemem()) / os.totalmem()) * 100),
    };
    
    // Check process memory
    const processMemory = process.memoryUsage();
    const processMemoryMB = {
      rss_mb: Math.round(processMemory.rss / 1024 / 1024),
      heap_total_mb: Math.round(processMemory.heapTotal / 1024 / 1024),
      heap_used_mb: Math.round(processMemory.heapUsed / 1024 / 1024),
      external_mb: Math.round(processMemory.external / 1024 / 1024),
    };
    
    // Determine overall status
    let overallStatus = 'healthy';
    const issues = [];
    
    if (mlServiceHealth.status === 'unhealthy') {
      overallStatus = 'degraded';
      issues.push('ML service unhealthy');
    }
    
    if (diskSpace.free_gb < 1) {
      overallStatus = 'degraded';
      issues.push('Low disk space (< 1GB)');
    }
    
    if (memoryUsage.usage_percent > 90) {
      overallStatus = 'degraded';
      issues.push('High memory usage (> 90%)');
    }
    
    const responseTime = Date.now() - startTime;
    
    res.json({
      status: overallStatus,
      issues: issues,
      checks: {
        ml_service: mlServiceHealth,
        disk_space: diskSpace,
        memory: memoryUsage,
        process_memory: processMemoryMB,
      },
      system: {
        platform: os.platform(),
        arch: os.arch(),
        node_version: process.version,
        uptime_seconds: Math.round(process.uptime()),
        cpu_count: os.cpus().length,
      },
      response_time_ms: responseTime,
      timestamp: new Date().toISOString(),
    });
  } catch (error) {
    res.status(500).json({
      status: 'error',
      error: error.message,
      timestamp: new Date().toISOString(),
    });
  }
});

/**
 * Call ML service health check
 * 
 * @returns {Promise<Object>} Health check result
 */
function callMLServiceHealth() {
  return new Promise((resolve, reject) => {
    const script = path.join(__dirname, '..', '..', 'ml_service', 'cardiac_risk_cli.py');
    const python = process.env.PYTHON_PATH || 'python';
    
    const proc = spawn(python, [script, '--health'], {
      cwd: path.join(__dirname, '..', '..'),
    });
    
    let stdout = '';
    let stderr = '';
    
    proc.stdout.on('data', (chunk) => {
      stdout += chunk.toString();
    });
    
    proc.stderr.on('data', (chunk) => {
      stderr += chunk.toString();
    });
    
    const timeout = setTimeout(() => {
      proc.kill();
      reject(new Error('ML service health check timeout'));
    }, 10000); // 10 second timeout
    
    proc.on('close', (code) => {
      clearTimeout(timeout);
      
      if (code !== 0) {
        reject(new Error(`ML service health check failed: ${stderr}`));
      } else {
        try {
          const result = JSON.parse(stdout.trim());
          resolve(result);
        } catch (e) {
          reject(new Error('Invalid JSON from ML service health check'));
        }
      }
    });
    
    proc.on('error', (err) => {
      clearTimeout(timeout);
      reject(err);
    });
  });
}

/**
 * Check disk space
 * 
 * @returns {Object} Disk space information
 */
function checkDiskSpace() {
  try {
    // Get disk space for current directory
    const stats = fs.statfsSync || fs.statSync;
    
    if (fs.statfsSync) {
      const diskStats = fs.statfsSync(__dirname);
      const totalGB = (diskStats.blocks * diskStats.bsize) / 1024 / 1024 / 1024;
      const freeGB = (diskStats.bfree * diskStats.bsize) / 1024 / 1024 / 1024;
      const usedGB = totalGB - freeGB;
      
      return {
        total_gb: Math.round(totalGB * 100) / 100,
        free_gb: Math.round(freeGB * 100) / 100,
        used_gb: Math.round(usedGB * 100) / 100,
        usage_percent: Math.round((usedGB / totalGB) * 100),
      };
    } else {
      // Fallback for systems without statfsSync
      return {
        total_gb: 'unknown',
        free_gb: 'unknown',
        used_gb: 'unknown',
        usage_percent: 'unknown',
        note: 'Disk space check not available on this platform',
      };
    }
  } catch (error) {
    return {
      error: error.message,
      note: 'Failed to check disk space',
    };
  }
}

module.exports = router;
