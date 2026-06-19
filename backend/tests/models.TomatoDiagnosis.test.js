/**
 * Unit tests for TomatoDiagnosis Model
 * 
 * Tests the batchId field and indexes for batch diagnosis feature
 * 
 * Requirements: 7.1, 7.2, 7.3, 7.4, 7.5
 */

const mongoose = require('mongoose');
const TomatoDiagnosis = require('../models/TomatoDiagnosis');

describe('TomatoDiagnosis Model - Batch Diagnosis', () => {
  // Connect to test database before running tests
  beforeAll(async () => {
    const mongoUri = process.env.MONGO_URI_TEST || 'mongodb://localhost:27017/tomato_test';
    if (mongoose.connection.readyState === 0) {
      await mongoose.connect(mongoUri);
    }
  });

  // Clean up test data after each test
  afterEach(async () => {
    await TomatoDiagnosis.deleteMany({ userId: /^test_batch_/ });
  });

  // Close database connection after all tests
  afterAll(async () => {
    await mongoose.connection.close();
  });

  describe('Schema - batchId field', () => {
    test('should accept batchId as a string', async () => {
      const diagnosis = new TomatoDiagnosis({
        userId: 'test_batch_user_001',
        diseaseClass: 'Early_Blight',
        diseaseNameVi: 'Đốm Lá Sớm',
        diseaseNameEn: 'Early Blight',
        confidence: 85.5,
        originalImagePath: '/uploads/test.jpg',
        batchId: '550e8400-e29b-41d4-a716-446655440000'
      });

      const savedDiagnosis = await diagnosis.save();
      expect(savedDiagnosis.batchId).toBe('550e8400-e29b-41d4-a716-446655440000');
    });

    test('should default batchId to null when not provided', async () => {
      const diagnosis = new TomatoDiagnosis({
        userId: 'test_batch_user_002',
        diseaseClass: 'Healthy',
        diseaseNameVi: 'Khỏe Mạnh',
        diseaseNameEn: 'Healthy',
        confidence: 98.2,
        originalImagePath: '/uploads/test2.jpg'
      });

      const savedDiagnosis = await diagnosis.save();
      expect(savedDiagnosis.batchId).toBeNull();
    });

    test('should accept null as batchId value (single diagnosis)', async () => {
      const diagnosis = new TomatoDiagnosis({
        userId: 'test_batch_user_003',
        diseaseClass: 'Late_Blight',
        diseaseNameVi: 'Đốm Lá Muộn',
        diseaseNameEn: 'Late Blight',
        confidence: 92.3,
        originalImagePath: '/uploads/test3.jpg',
        batchId: null
      });

      const savedDiagnosis = await diagnosis.save();
      expect(savedDiagnosis.batchId).toBeNull();
    });

    test('should allow batchId to be optional (not required)', async () => {
      const diagnosis = new TomatoDiagnosis({
        userId: 'test_batch_user_004',
        diseaseClass: 'Septoria_Leaf_Spot',
        diseaseNameVi: 'Đốm Lá Septoria',
        diseaseNameEn: 'Septoria Leaf Spot',
        confidence: 78.9,
        originalImagePath: '/uploads/test4.jpg'
      });

      await expect(diagnosis.save()).resolves.toBeTruthy();
    });
  });

  describe('Migration - Existing records compatibility', () => {
    test('should find existing records with null batchId', async () => {
      // Create multiple diagnoses without batchId (simulating existing records)
      const diagnoses = [
        {
          userId: 'test_batch_user_migration_001',
          diseaseClass: 'Bacterial_Spot',
          diseaseNameVi: 'Đốm Khuẩn',
          diseaseNameEn: 'Bacterial Spot',
          confidence: 82.1,
          originalImagePath: '/uploads/migration1.jpg'
        },
        {
          userId: 'test_batch_user_migration_002',
          diseaseClass: 'Leaf_Mold',
          diseaseNameVi: 'Nấm Lá',
          diseaseNameEn: 'Leaf Mold',
          confidence: 89.5,
          originalImagePath: '/uploads/migration2.jpg'
        }
      ];

      await TomatoDiagnosis.insertMany(diagnoses);

      // Query for records with null batchId
      const results = await TomatoDiagnosis.find({ batchId: null });
      expect(results.length).toBeGreaterThanOrEqual(2);
      results.forEach(record => {
        expect(record.batchId).toBeNull();
      });
    });

    test('should not affect existing records when adding batchId field', async () => {
      // Create a diagnosis without batchId
      const oldDiagnosis = await TomatoDiagnosis.create({
        userId: 'test_batch_user_migration_003',
        diseaseClass: 'Spider_Mites',
        diseaseNameVi: 'Nhện Đỏ',
        diseaseNameEn: 'Spider Mites',
        confidence: 76.8,
        originalImagePath: '/uploads/migration3.jpg'
      });

      // Retrieve it back
      const retrieved = await TomatoDiagnosis.findById(oldDiagnosis._id);
      expect(retrieved.batchId).toBeNull();
      expect(retrieved.diseaseClass).toBe('Spider_Mites');
      expect(retrieved.confidence).toBe(76.8);
    });
  });

  describe('Indexes - batchId queries', () => {
    test('should efficiently query diagnoses by batchId', async () => {
      const batchId = '123e4567-e89b-12d3-a456-426614174000';

      // Create multiple diagnoses with same batchId
      const diagnoses = [
        {
          userId: 'test_batch_user_idx_001',
          diseaseClass: 'Early_Blight',
          diseaseNameVi: 'Đốm Lá Sớm',
          diseaseNameEn: 'Early Blight',
          confidence: 85.0,
          originalImagePath: '/uploads/batch1_img1.jpg',
          batchId
        },
        {
          userId: 'test_batch_user_idx_001',
          diseaseClass: 'Healthy',
          diseaseNameVi: 'Khỏe Mạnh',
          diseaseNameEn: 'Healthy',
          confidence: 95.0,
          originalImagePath: '/uploads/batch1_img2.jpg',
          batchId
        },
        {
          userId: 'test_batch_user_idx_001',
          diseaseClass: 'Late_Blight',
          diseaseNameVi: 'Đốm Lá Muộn',
          diseaseNameEn: 'Late Blight',
          confidence: 88.0,
          originalImagePath: '/uploads/batch1_img3.jpg',
          batchId
        }
      ];

      await TomatoDiagnosis.insertMany(diagnoses);

      // Query by batchId
      const results = await TomatoDiagnosis.find({ batchId }).explain('executionStats');
      
      // Verify results
      expect(results.executionStats.nReturned).toBe(3);
      
      // Verify index is used (index name should be 'batchId_1')
      const usedIndex = results.executionStats.executionStages.indexName || 
                        results.executionStats.executionStages.inputStage?.indexName;
      expect(usedIndex).toMatch(/batchId/);
    });

    test('should efficiently query diagnoses by userId and batchId (compound index)', async () => {
      const userId = 'test_batch_user_idx_002';
      const batchId1 = '223e4567-e89b-12d3-a456-426614174001';
      const batchId2 = '323e4567-e89b-12d3-a456-426614174002';

      // Create diagnoses with different batchIds for same user
      const diagnoses = [
        {
          userId,
          diseaseClass: 'Target_Spot',
          diseaseNameVi: 'Đốm Mục Tiêu',
          diseaseNameEn: 'Target Spot',
          confidence: 81.0,
          originalImagePath: '/uploads/batch2_img1.jpg',
          batchId: batchId1
        },
        {
          userId,
          diseaseClass: 'Yellow_Leaf_Curl_Virus',
          diseaseNameVi: 'Virus Cuộn Lá Vàng',
          diseaseNameEn: 'Yellow Leaf Curl Virus',
          confidence: 93.0,
          originalImagePath: '/uploads/batch2_img2.jpg',
          batchId: batchId1
        },
        {
          userId,
          diseaseClass: 'Mosaic_Virus',
          diseaseNameVi: 'Virus Khảm',
          diseaseNameEn: 'Mosaic Virus',
          confidence: 87.0,
          originalImagePath: '/uploads/batch3_img1.jpg',
          batchId: batchId2
        }
      ];

      await TomatoDiagnosis.insertMany(diagnoses);

      // Query by userId and batchId
      const results = await TomatoDiagnosis.find({ userId, batchId: batchId1 });
      
      expect(results.length).toBe(2);
      results.forEach(record => {
        expect(record.userId).toBe(userId);
        expect(record.batchId).toBe(batchId1);
      });
    });

    test('should efficiently query and sort diagnoses by batchId and timestamp (compound index)', async () => {
      const batchId = '423e4567-e89b-12d3-a456-426614174003';

      // Create diagnoses with slight time differences
      const diagnoses = [
        {
          userId: 'test_batch_user_idx_003',
          diseaseClass: 'Early_Blight',
          diseaseNameVi: 'Đốm Lá Sớm',
          diseaseNameEn: 'Early Blight',
          confidence: 84.0,
          originalImagePath: '/uploads/batch4_img1.jpg',
          batchId,
          timestamp: new Date('2024-01-01T10:00:00Z')
        },
        {
          userId: 'test_batch_user_idx_003',
          diseaseClass: 'Healthy',
          diseaseNameVi: 'Khỏe Mạnh',
          diseaseNameEn: 'Healthy',
          confidence: 96.0,
          originalImagePath: '/uploads/batch4_img2.jpg',
          batchId,
          timestamp: new Date('2024-01-01T10:00:05Z')
        },
        {
          userId: 'test_batch_user_idx_003',
          diseaseClass: 'Late_Blight',
          diseaseNameVi: 'Đốm Lá Muộn',
          diseaseNameEn: 'Late Blight',
          confidence: 91.0,
          originalImagePath: '/uploads/batch4_img3.jpg',
          batchId,
          timestamp: new Date('2024-01-01T10:00:10Z')
        }
      ];

      await TomatoDiagnosis.insertMany(diagnoses);

      // Query by batchId and sort by timestamp
      const results = await TomatoDiagnosis
        .find({ batchId })
        .sort({ timestamp: 1 })
        .lean();
      
      expect(results.length).toBe(3);
      expect(results[0].diseaseClass).toBe('Early_Blight');
      expect(results[1].diseaseClass).toBe('Healthy');
      expect(results[2].diseaseClass).toBe('Late_Blight');
      
      // Verify timestamps are in ascending order
      expect(results[0].timestamp.getTime()).toBeLessThan(results[1].timestamp.getTime());
      expect(results[1].timestamp.getTime()).toBeLessThan(results[2].timestamp.getTime());
    });
  });

  describe('Batch grouping queries', () => {
    test('should group diagnoses by batchId', async () => {
      const batchId1 = '523e4567-e89b-12d3-a456-426614174004';
      const batchId2 = '623e4567-e89b-12d3-a456-426614174005';

      // Create multiple batches
      const diagnoses = [
        // Batch 1
        {
          userId: 'test_batch_user_group_001',
          diseaseClass: 'Early_Blight',
          diseaseNameVi: 'Đốm Lá Sớm',
          diseaseNameEn: 'Early Blight',
          confidence: 85.0,
          originalImagePath: '/uploads/b1_img1.jpg',
          batchId: batchId1
        },
        {
          userId: 'test_batch_user_group_001',
          diseaseClass: 'Healthy',
          diseaseNameVi: 'Khỏe Mạnh',
          diseaseNameEn: 'Healthy',
          confidence: 97.0,
          originalImagePath: '/uploads/b1_img2.jpg',
          batchId: batchId1
        },
        // Batch 2
        {
          userId: 'test_batch_user_group_001',
          diseaseClass: 'Late_Blight',
          diseaseNameVi: 'Đốm Lá Muộn',
          diseaseNameEn: 'Late Blight',
          confidence: 89.0,
          originalImagePath: '/uploads/b2_img1.jpg',
          batchId: batchId2
        },
        {
          userId: 'test_batch_user_group_001',
          diseaseClass: 'Septoria_Leaf_Spot',
          diseaseNameVi: 'Đốm Lá Septoria',
          diseaseNameEn: 'Septoria Leaf Spot',
          confidence: 79.0,
          originalImagePath: '/uploads/b2_img2.jpg',
          batchId: batchId2
        },
        {
          userId: 'test_batch_user_group_001',
          diseaseClass: 'Bacterial_Spot',
          diseaseNameVi: 'Đốm Khuẩn',
          diseaseNameEn: 'Bacterial Spot',
          confidence: 82.0,
          originalImagePath: '/uploads/b2_img3.jpg',
          batchId: batchId2
        }
      ];

      await TomatoDiagnosis.insertMany(diagnoses);

      // Aggregate by batchId
      const batches = await TomatoDiagnosis.aggregate([
        {
          $match: {
            userId: 'test_batch_user_group_001',
            batchId: { $ne: null }
          }
        },
        {
          $group: {
            _id: '$batchId',
            count: { $sum: 1 },
            avgConfidence: { $avg: '$confidence' }
          }
        },
        {
          $sort: { _id: 1 }
        }
      ]);

      expect(batches.length).toBe(2);
      expect(batches[0]._id).toBe(batchId1);
      expect(batches[0].count).toBe(2);
      expect(batches[1]._id).toBe(batchId2);
      expect(batches[1].count).toBe(3);
    });

    test('should separate single diagnoses (null batchId) from batch diagnoses', async () => {
      const batchId = '723e4567-e89b-12d3-a456-426614174006';
      const userId = 'test_batch_user_group_002';

      const diagnoses = [
        // Single diagnoses
        {
          userId,
          diseaseClass: 'Healthy',
          diseaseNameVi: 'Khỏe Mạnh',
          diseaseNameEn: 'Healthy',
          confidence: 99.0,
          originalImagePath: '/uploads/single1.jpg',
          batchId: null
        },
        {
          userId,
          diseaseClass: 'Early_Blight',
          diseaseNameVi: 'Đốm Lá Sớm',
          diseaseNameEn: 'Early Blight',
          confidence: 86.0,
          originalImagePath: '/uploads/single2.jpg',
          batchId: null
        },
        // Batch diagnoses
        {
          userId,
          diseaseClass: 'Late_Blight',
          diseaseNameVi: 'Đốm Lá Muộn',
          diseaseNameEn: 'Late Blight',
          confidence: 90.0,
          originalImagePath: '/uploads/batch_img1.jpg',
          batchId
        },
        {
          userId,
          diseaseClass: 'Target_Spot',
          diseaseNameVi: 'Đốm Mục Tiêu',
          diseaseNameEn: 'Target Spot',
          confidence: 83.0,
          originalImagePath: '/uploads/batch_img2.jpg',
          batchId
        }
      ];

      await TomatoDiagnosis.insertMany(diagnoses);

      // Query single diagnoses
      const singleDiagnoses = await TomatoDiagnosis.find({ userId, batchId: null });
      expect(singleDiagnoses.length).toBe(2);

      // Query batch diagnoses
      const batchDiagnoses = await TomatoDiagnosis.find({ userId, batchId: { $ne: null } });
      expect(batchDiagnoses.length).toBe(2);

      // Query specific batch
      const specificBatch = await TomatoDiagnosis.find({ userId, batchId });
      expect(specificBatch.length).toBe(2);
    });
  });

  describe('Index verification', () => {
    test('should have batchId index defined', async () => {
      const indexes = await TomatoDiagnosis.collection.getIndexes();
      
      // Check for single batchId index
      expect(indexes).toHaveProperty('batchId_1');
    });

    test('should have compound index (userId, batchId) defined', async () => {
      const indexes = await TomatoDiagnosis.collection.getIndexes();
      
      // Check for compound index userId_1_batchId_1
      expect(indexes).toHaveProperty('userId_1_batchId_1');
    });

    test('should have compound index (batchId, timestamp) defined', async () => {
      const indexes = await TomatoDiagnosis.collection.getIndexes();
      
      // Check for compound index batchId_1_timestamp_1
      expect(indexes).toHaveProperty('batchId_1_timestamp_1');
    });
  });
});
