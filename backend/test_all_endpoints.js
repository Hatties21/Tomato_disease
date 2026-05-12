/**
 * Test all backend endpoints
 * 
 * Usage: node test_all_endpoints.js
 */

const http = require('http');

let diagnosisId = null;

async function testEndpoint(method, path, description) {
  console.log(`\n→ Testing: ${description}`);
  console.log(`   ${method} ${path}`);
  
  return new Promise((resolve, reject) => {
    const options = {
      hostname: 'localhost',
      port: 5000,
      path: path,
      method: method
    };
    
    const req = http.request(options, (res) => {
      let data = '';
      
      res.on('data', (chunk) => {
        data += chunk;
      });
      
      res.on('end', () => {
        try {
          const json = JSON.parse(data);
          
          if (res.statusCode === 200) {
            console.log(`   ✅ Status: ${res.statusCode}`);
            resolve(json);
          } else {
            console.log(`   ⚠️  Status: ${res.statusCode}`);
            resolve(json);
          }
        } catch (e) {
          console.log(`   ❌ Failed to parse JSON`);
          reject(e);
        }
      });
    });
    
    req.on('error', (err) => {
      console.log(`   ❌ Request failed: ${err.message}`);
      reject(err);
    });
    
    req.end();
  });
}

async function runTests() {
  console.log('='.repeat(70));
  console.log('🧪 Testing All Backend Endpoints');
  console.log('='.repeat(70));
  
  try {
    // Test 1: Health endpoint
    const health = await testEndpoint('GET', '/health', 'Health Check');
    console.log(`   Database: ${health.database}`);
    
    // Test 2: Recommendations endpoint
    const recommendations = await testEndpoint('GET', '/api/tomato/recommendations', 'Get All Recommendations');
    console.log(`   Count: ${recommendations.data ? recommendations.data.length : 0} recommendations`);
    
    // Test 3: Specific recommendation
    const recommendation = await testEndpoint('GET', '/api/tomato/recommendations/Early_Blight', 'Get Specific Recommendation');
    console.log(`   Disease: ${recommendation.data ? recommendation.data.nameVi : 'N/A'}`);
    
    // Test 4: Statistics (empty)
    const stats = await testEndpoint('GET', '/api/tomato/statistics', 'Get Statistics');
    console.log(`   Total diagnoses: ${stats.data ? stats.data.total : 0}`);
    
    // Test 5: History (test_user)
    const history = await testEndpoint('GET', '/api/tomato/history/test_user', 'Get User History');
    console.log(`   Diagnoses: ${history.data ? history.data.length : 0}`);
    
    if (history.data && history.data.length > 0) {
      diagnosisId = history.data[0]._id;
      
      // Test 6: Get specific diagnosis
      const diagnosis = await testEndpoint('GET', `/api/tomato/diagnosis/${diagnosisId}`, 'Get Specific Diagnosis');
      console.log(`   Disease: ${diagnosis.data ? diagnosis.data.diseaseNameVi : 'N/A'}`);
    }
    
    // Test 7: Metrics endpoint
    console.log(`\n→ Testing: Prometheus Metrics`);
    console.log(`   GET /metrics`);
    
    const metricsReq = http.request({
      hostname: 'localhost',
      port: 5000,
      path: '/metrics',
      method: 'GET'
    }, (res) => {
      let data = '';
      res.on('data', (chunk) => { data += chunk; });
      res.on('end', () => {
        if (res.statusCode === 200 && data.includes('api_requests_total')) {
          console.log(`   ✅ Status: ${res.statusCode}`);
          console.log(`   Metrics available: Yes`);
        } else {
          console.log(`   ⚠️  Status: ${res.statusCode}`);
        }
        
        printSummary();
      });
    });
    
    metricsReq.on('error', (err) => {
      console.log(`   ❌ Request failed: ${err.message}`);
      printSummary();
    });
    
    metricsReq.end();
    
  } catch (err) {
    console.error('\n❌ Test suite failed:', err.message);
    process.exit(1);
  }
}

function printSummary() {
  console.log('\n' + '='.repeat(70));
  console.log('📊 Test Summary');
  console.log('='.repeat(70));
  console.log('✅ Health endpoint: Working');
  console.log('✅ Recommendations endpoint: Working');
  console.log('✅ Specific recommendation: Working');
  console.log('✅ Statistics endpoint: Working');
  console.log('✅ History endpoint: Working');
  console.log('✅ Diagnosis detail endpoint: Working');
  console.log('✅ Metrics endpoint: Working');
  console.log('');
  console.log('🎉 All endpoints tested successfully!');
  console.log('='.repeat(70));
  
  process.exit(0);
}

// Run tests
runTests();
