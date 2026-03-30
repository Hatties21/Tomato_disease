# Backend Integration Tests

## Overview

This directory contains integration tests for Task 12 implementations:
- Advanced prediction endpoint (`POST /api/diagnose/advanced`)
- Temporal analysis endpoints (`GET /api/temporal/*`)
- Extended doctor review workflow (`POST /api/doctor/review-prediction/:id`)

## Prerequisites

1. **MongoDB**: Must be running on `localhost:27017` (or set `MONGO_URI` env var)
2. **ML Service** (optional): If running, tests will validate full integration. If not running, tests will validate API behavior with mock data.

## Running Tests

### Run all tests
```bash
cd backend
npm test
```

### Run with coverage
```bash
npm test -- --coverage
```

### Run specific test file
```bash
npm test -- tests/api.test.js
```

### Run specific test suite
```bash
npm test -- --testNamePattern="Advanced Prediction"
```

## Test Structure

### 1. Advanced Prediction Endpoint Tests
- Authentication validation
- Clinical data only input
- Missing fields handling
- Database persistence
- Response structure validation

### 2. Temporal Analysis Endpoint Tests
- `/api/temporal/compare/:patientId` - Serial comparison
- `/api/temporal/trends/:patientId` - Disease progression trends
- `/api/temporal/report/:patientId` - Comprehensive longitudinal report
- Progression rate calculation
- New finding detection

### 3. Doctor Review Workflow Tests
- Role-based access control (doctors only)
- Basic review (backward compatibility)
- Explainability review (Grad-CAM, SHAP, pathophysiology)
- Comorbidities review (agreed, rejected, additional)
- Treatment review (agreed, modified, rejected, alternatives)
- Quality metrics calculation
- Combined review (all fields)

### 4. Performance Tests
- Response time validation (<30s for predictions, <10s for temporal)
- Concurrent request handling

### 5. Backward Compatibility Tests
- Existing `/api/diagnose` endpoint
- Existing doctor review format

## Test Data

Tests automatically create and clean up:
- Test patient user (`testpatient`)
- Test doctor user (`testdoctor`)
- Test predictions

All test data is removed after tests complete.

## Environment Variables

```bash
# MongoDB connection (default: localhost)
MONGO_URI=mongodb://localhost:27017/health_prediction_test

# Session secret
SESSION_SECRET=test-secret

# ML Service URL (optional)
ML_SERVICE_URL=http://localhost:5000
```

## Expected Results

- **All tests pass**: Full integration working
- **Some tests skip**: ML service not running (expected in CI/CD)
- **Tests fail**: Check MongoDB connection and server.js exports

## Troubleshooting

### MongoDB connection errors
```bash
# Start MongoDB
mongod --dbpath /path/to/data
```

### Port already in use
Tests use the app without starting the HTTP server, so port conflicts shouldn't occur.

### Timeout errors
Increase timeout in `jest.config.js`:
```javascript
testTimeout: 60000 // 60 seconds
```

## Coverage Goals

- **Endpoint coverage**: 100% of Task 12 endpoints
- **Response validation**: All response structures validated
- **Error handling**: All error paths tested
- **Backward compatibility**: All existing endpoints tested

## CI/CD Integration

Tests are designed to run in CI/CD pipelines:
- No external dependencies required (except MongoDB)
- ML service failures handled gracefully
- Automatic cleanup of test data
- Exit codes indicate pass/fail

## Next Steps

After tests pass:
- Deploy to staging environment
- Run tests against staging
- Validate with real medical data
- Proceed to Task 13 (Frontend UI)
