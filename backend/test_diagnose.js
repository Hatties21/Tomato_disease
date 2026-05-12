/**
 * Test script for diagnose endpoint
 * 
 * Usage: node test_diagnose.js
 */

const fs = require('fs');
const path = require('path');
const FormData = require('form-data');
const http = require('http');

async function testDiagnose() {
  console.log('='.repeat(70));
  console.log('🧪 Testing Diagnose Endpoint');
  console.log('='.repeat(70));
  
  // Check if test image exists
  const testImagePath = path.join(__dirname, '../../test_tomato.jpg');
  
  if (!fs.existsSync(testImagePath)) {
    console.error('❌ Test image not found:', testImagePath);
    process.exit(1);
  }
  
  console.log('✓ Test image found:', testImagePath);
  console.log('');
  
  // Create form data
  const form = new FormData();
  form.append('image', fs.createReadStream(testImagePath));
  form.append('userId', 'test_user');
  
  console.log('→ Sending POST request to http://localhost:5000/api/tomato/diagnose');
  console.log('');
  
  const startTime = Date.now();
  
  // Send request
  const options = {
    hostname: 'localhost',
    port: 5000,
    path: '/api/tomato/diagnose',
    method: 'POST',
    headers: form.getHeaders()
  };
  
  return new Promise((resolve, reject) => {
    const req = http.request(options, (res) => {
      let data = '';
      
      res.on('data', (chunk) => {
        data += chunk;
      });
      
      res.on('end', () => {
        const duration = Date.now() - startTime;
        
        console.log('✓ Response received');
        console.log('');
        console.log('Status Code:', res.statusCode);
        console.log('Duration:', duration, 'ms');
        console.log('');
        console.log('Response:');
        console.log('='.repeat(70));
        
        try {
          const json = JSON.parse(data);
          console.log(JSON.stringify(json, null, 2));
          
          if (json.success) {
            console.log('');
            console.log('='.repeat(70));
            console.log('✅ TEST PASSED');
            console.log('='.repeat(70));
            console.log('');
            console.log('📊 Results:');
            console.log(`   Disease: ${json.diagnosis.diseaseNameVi} (${json.diagnosis.diseaseNameEn})`);
            console.log(`   Confidence: ${json.diagnosis.confidence}%`);
            if (json.diagnosis.rawConfidence && json.diagnosis.rawConfidence !== json.diagnosis.confidence) {
              console.log(`   Raw Confidence: ${json.diagnosis.rawConfidence}%`);
            }
            console.log(`   Reliable: ${json.diagnosis.isReliable !== false ? '✅ Yes' : '⚠️ No'}`);
            console.log(`   Diagnosis ID: ${json.diagnosisId}`);
            console.log(`   Heatmap: ${json.heatmap || 'N/A'}`);
            console.log(`   Processing Time: ${json.performance.total_time_ms}ms`);
            console.log('');
            
            // Display warnings if present
            if (json.warnings && json.warnings.length > 0) {
              console.log('⚠️  Warnings:');
              json.warnings.forEach((warning, idx) => {
                console.log(`   ${idx + 1}. [${warning.level}] ${warning.message}`);
                console.log(`      ${warning.details}`);
              });
              console.log('');
            }
            
            // Display OOD detection info
            if (json.oodDetection) {
              console.log('🔍 OOD Detection:');
              console.log(`   Action: ${json.oodDetection.action}`);
              console.log(`   Confidence Level: ${json.oodDetection.confidenceLevel}`);
              console.log(`   OOD Score: ${(json.oodDetection.oodScore * 100).toFixed(1)}%`);
              console.log('');
            }
            
            // Display quality check info
            if (json.qualityCheck) {
              console.log('📸 Quality Check:');
              console.log(`   Overall Quality: ${json.qualityCheck.overallQuality}`);
              console.log(`   Quality Score: ${(json.qualityCheck.qualityScore * 100).toFixed(1)}%`);
              console.log(`   Action: ${json.qualityCheck.action}`);
              if (json.qualityCheck.issues && json.qualityCheck.issues.length > 0) {
                console.log(`   Issues: ${json.qualityCheck.issues.join(', ')}`);
              }
              console.log('');
            }
            
            // Display calibration info
            if (json.calibration) {
              console.log('⚙️  Calibration:');
              console.log(`   OOD Adjustment: ${(json.calibration.oodAdjustment * 100).toFixed(1)}%`);
              console.log(`   Quality Adjustment: ${(json.calibration.qualityAdjustment * 100).toFixed(1)}%`);
              console.log(`   Total Adjustment: ${(json.calibration.totalAdjustment * 100).toFixed(1)}%`);
              console.log('');
            }
            
            console.log('🔝 Top 3 Predictions:');
            json.diagnosis.top3Predictions.forEach((pred, idx) => {
              console.log(`   ${idx + 1}. ${pred.name_vi || pred.nameVi} - ${pred.confidence}%`);
            });
            
            if (json.recommendation) {
              console.log('');
              console.log('💊 Recommendation:');
              console.log(`   ${json.recommendation.nameVi}`);
            }
            
            resolve(json);
          } else {
            console.log('');
            console.log('='.repeat(70));
            console.log('❌ TEST FAILED');
            console.log('='.repeat(70));
            console.log('Error:', json.error);
            reject(new Error(json.error.message));
          }
        } catch (e) {
          console.log(data);
          console.log('');
          console.log('❌ Failed to parse JSON response');
          reject(e);
        }
      });
    });
    
    req.on('error', (err) => {
      console.error('❌ Request failed:', err.message);
      reject(err);
    });
    
    form.pipe(req);
  });
}

// Run test
testDiagnose()
  .then(() => {
    console.log('');
    console.log('✅ All tests passed');
    process.exit(0);
  })
  .catch((err) => {
    console.error('');
    console.error('❌ Test failed:', err.message);
    process.exit(1);
  });
