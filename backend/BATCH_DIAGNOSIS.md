# Batch Diagnosis Configuration Guide

## Overview

Batch Diagnosis cho phép xử lý nhiều ảnh lá cà chua cùng lúc (1-10 ảnh) với khả năng kiểm soát concurrency để tối ưu hiệu suất và tránh quá tải ML service.

## Dependencies

Tính năng này sử dụng các dependencies sau:

- **p-limit** (v3.1.0): Thư viện quản lý concurrency cho async operations
- **multer**: Middleware xử lý multipart/form-data file uploads
- **express**: Web framework

## Environment Configuration

Thêm các biến môi trường sau vào file `.env` (xem `.env.example` cho mẫu):

```env
# Batch diagnosis configuration
BATCH_CONCURRENCY_LIMIT=3      # Số request đồng thời tối đa gửi đến ML service
IMAGE_TIMEOUT_MS=30000          # Timeout cho mỗi ảnh (milliseconds)
BATCH_TIMEOUT_MS=120000         # Timeout cho toàn bộ batch (milliseconds)
```

### Configuration Parameters

#### BATCH_CONCURRENCY_LIMIT
- **Mặc định**: 3
- **Mô tả**: Số lượng requests tối đa được gửi đồng thời đến ML service
- **Lý do**: Giới hạn này ngăn chặn quá tải ML service khi xử lý batch lớn
- **Điều chỉnh**:
  - Tăng giá trị nếu ML service có tài nguyên mạnh (GPU, CPU nhiều cores)
  - Giảm giá trị nếu gặp lỗi timeout hoặc memory issues

#### IMAGE_TIMEOUT_MS
- **Mặc định**: 30000 (30 giây)
- **Mô tả**: Thời gian timeout tối đa cho việc xử lý một ảnh
- **Lý do**: Ngăn chặn requests bị treo vô thời hạn nếu ML service gặp vấn đề
- **Điều chỉnh**:
  - Tăng nếu ảnh có độ phân giải cao và ML service cần thời gian xử lý lâu hơn
  - Giảm nếu muốn phản hồi nhanh hơn và chấp nhận timeout sớm hơn

#### BATCH_TIMEOUT_MS
- **Mặc định**: 120000 (120 giây = 2 phút)
- **Mô tả**: Thời gian timeout tối đa cho toàn bộ batch request
- **Lý do**: Ngăn chặn requests batch bị treo quá lâu, đảm bảo response time hợp lý
- **Điều chỉnh**:
  - Tăng nếu cho phép batch lớn hơn hoặc xử lý chậm hơn
  - Giảm nếu muốn đảm bảo response time nhanh hơn

## How It Works

### Concurrency Control với p-limit

```javascript
const pLimit = require('p-limit');

// Tạo limiter với concurrency limit từ config
const limit = pLimit(process.env.BATCH_CONCURRENCY_LIMIT || 3);

// Xử lý nhiều ảnh song song với giới hạn
const promises = images.map(image => 
  limit(() => processImage(image))
);

const results = await Promise.allSettled(promises);
```

### Flow Diagram

```
Client
  │
  └─> POST /api/tomato/diagnose-batch (1-10 images)
       │
       ├─> Validate files (format, size)
       │
       ├─> Create batchId (UUID)
       │
       ├─> Process với p-limit (3 concurrent)
       │    │
       │    ├─> Image 1 ──┐
       │    ├─> Image 2 ──┼─> ML Service (max 3 concurrent)
       │    ├─> Image 3 ──┘
       │    ├─> Image 4 (queued)
       │    └─> ...
       │
       ├─> Collect results (success + errors)
       │
       └─> Return batch response
```

## API Endpoints

### POST /api/tomato/diagnose-batch

**Request:**
- Content-Type: `multipart/form-data`
- Field: `images` (1-10 files)
- Optional field: `userId`

**Response:**
```json
{
  "success": true,
  "batchId": "uuid-v4",
  "timestamp": "2024-01-15T10:30:00.000Z",
  "summary": {
    "total": 5,
    "successful": 4,
    "failed": 1,
    "processingTimeMs": 12500
  },
  "results": [
    {
      "filename": "leaf1.jpg",
      "status": "success",
      "data": { /* diagnosis data */ }
    },
    {
      "filename": "leaf2.jpg",
      "status": "error",
      "error": {
        "code": "ML_SERVICE_TIMEOUT",
        "message": "Processing timeout after 30 seconds"
      }
    }
  ]
}
```

## Performance Considerations

### Optimal Settings

Dựa trên testing với ML service điển hình:

| Batch Size | Concurrency | Expected Time | Notes |
|------------|-------------|---------------|-------|
| 1-3 images | 3 | 10-30s | Ideal for quick responses |
| 4-7 images | 3 | 20-60s | Good balance |
| 8-10 images | 3 | 40-90s | May approach timeout |

### Tuning Tips

1. **Monitor ML service load**: Kiểm tra CPU/GPU usage khi tăng concurrency
2. **Test timeout values**: Chạy batch test với ảnh thực tế để xác định timeout phù hợp
3. **Database performance**: Index `batchId` field để query nhanh hơn
4. **Memory usage**: Monitor memory khi xử lý batch lớn với concurrent requests

## Troubleshooting

### Common Issues

#### 1. Nhiều timeouts trong batch
**Triệu chứng**: Nhiều ảnh trả về `ML_SERVICE_TIMEOUT`

**Giải pháp**:
- Tăng `IMAGE_TIMEOUT_MS`
- Giảm `BATCH_CONCURRENCY_LIMIT` để giảm tải ML service
- Kiểm tra ML service health và performance

#### 2. Batch timeout trước khi hoàn thành
**Triệu chứng**: Batch trả về kết quả không đầy đủ với error `BATCH_TIMEOUT`

**Giải pháp**:
- Tăng `BATCH_TIMEOUT_MS`
- Giảm số ảnh tối đa cho phép trong batch
- Tối ưu ML service processing time

#### 3. Memory usage cao
**Triệu chứng**: Server sử dụng nhiều memory khi xử lý batch

**Giải pháp**:
- Giảm `BATCH_CONCURRENCY_LIMIT`
- Giới hạn file size nghiêm ngặt hơn
- Cleanup temporary files sau mỗi request

## Best Practices

1. **Start with defaults**: Sử dụng các giá trị mặc định trước khi tune
2. **Monitor in production**: Theo dõi metrics (processing time, success rate, timeouts)
3. **Log configuration**: Ghi log các config values khi server khởi động
4. **Document changes**: Ghi chú lý do khi thay đổi config values
5. **Test thoroughly**: Test với batch sizes khác nhau trước khi deploy

## Related Files

- `routes/tomato.js`: Batch diagnosis route handlers
- `models/TomatoDiagnosis.js`: Database schema với `batchId` field
- `monitoring/prometheus.js`: Metrics collection cho batch processing

## References

- [p-limit documentation](https://github.com/sindresorhus/p-limit)
- [Requirements Document](../../.kiro/specs/batch-diagnosis/requirements.md)
- [Design Document](../../.kiro/specs/batch-diagnosis/design.md)
