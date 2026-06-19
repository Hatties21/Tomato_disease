/**
 * Tomato Diagnosis Model
 * 
 * Mongoose schema for storing tomato disease diagnosis records
 * 
 * Requirements: 6.1
 */

const mongoose = require('mongoose');

const tomatoDiagnosisSchema = new mongoose.Schema({
  // User information
  userId: {
    type: String,
    required: true,
    index: true
  },
  
  // Disease classification results
  diseaseClass: {
    type: String,
    required: true,
    enum: [
      'Bacterial_Spot',
      'Early_Blight',
      'Late_Blight',
      'Leaf_Mold',
      'Septoria_Leaf_Spot',
      'Spider_Mites',
      'Target_Spot',
      'Yellow_Leaf_Curl_Virus',
      'Mosaic_Virus',
      'Healthy'
    ],
    index: true
  },
  
  diseaseNameVi: {
    type: String,
    required: true
  },
  
  diseaseNameEn: {
    type: String,
    required: true
  },
  
  confidence: {
    type: Number,
    required: true,
    min: 0,
    max: 100
  },
  
  // NEW: Reliability fields
  rawConfidence: {
    type: Number,
    default: null,
    min: 0,
    max: 100
  },
  
  isReliable: {
    type: Boolean,
    default: true
  },
  
  warnings: [{
    level: String,  // CRITICAL, HIGH, MEDIUM, LOW
    type: String,   // OUT_OF_DISTRIBUTION, UNCERTAIN, BLUR, BRIGHTNESS, etc.
    message: String,
    details: String,
    suggestion: String
  }],
  
  oodDetection: {
    isOod: {
      type: Boolean,
      default: false
    },
    confidenceLevel: {
      type: String,
      enum: ['VERY_LOW', 'LOW', 'MEDIUM', 'HIGH'],
      default: 'HIGH'
    },
    oodScore: {
      type: Number,
      default: 0.0,
      min: 0,
      max: 1
    },
    action: {
      type: String,
      enum: ['REJECT', 'WARNING', 'ACCEPT'],
      default: 'ACCEPT'
    }
  },
  
  qualityCheck: {
    overallQuality: {
      type: String,
      enum: ['EXCELLENT', 'GOOD', 'FAIR', 'POOR', 'UNACCEPTABLE'],
      default: 'GOOD'
    },
    qualityScore: {
      type: Number,
      default: 1.0,
      min: 0,
      max: 1
    },
    action: {
      type: String,
      enum: ['ACCEPT', 'WARNING', 'REJECT'],
      default: 'ACCEPT'
    },
    issues: [String]
  },
  
  calibration: {
    oodAdjustment: Number,
    qualityAdjustment: Number,
    totalAdjustment: Number
  },
  
  // Top-3 predictions
  top3Predictions: [{
    class: {
      type: String,
      required: true
    },
    nameVi: {
      type: String,
      required: true
    },
    nameEn: {
      type: String,
      required: true
    },
    confidence: {
      type: Number,
      required: true,
      min: 0,
      max: 100
    }
  }],
  
  // Image paths
  originalImagePath: {
    type: String,
    required: true
  },
  
  heatmapImagePath: {
    type: String,
    default: null
  },

  overlayImagePath: {
    type: String,
    default: null
  },

  // Recommendation
  recommendation: {
    nameVi: String,
    nameEn: String,
    symptoms: String,
    cause: String,
    treatment: String,
    prevention: String
  },

  severity: {
    severity: {
      type: String,
      enum: ['healthy', 'mild', 'moderate', 'severe', 'critical', 'unknown'],
      default: 'unknown'
    },
    severityVi: {
      type: String,
      default: 'Chưa xác định'
    },
    severityEn: {
      type: String,
      default: 'Unknown'
    },
    severityLevel: {
      type: Number,
      default: -1
    },
    severityColor: {
      type: String,
      default: '#6b7280'
    },
    affectedPercentage: {
      type: Number,
      min: 0,
      max: 100,
      default: 0
    },
    maxActivation: {
      type: Number,
      min: 0,
      max: 1,
      default: null
    },
    meanActivation: {
      type: Number,
      min: 0,
      max: 1,
      default: null
    }
  },
  
  // Timestamps
  timestamp: {
    type: Date,
    default: Date.now,
    index: true
  },
  
  // Review fields (for expert review)
  reviewedBy: {
    type: String,
    default: null
  },
  
  reviewStatus: {
    type: String,
    enum: ['pending', 'approved', 'rejected', 'needs_review'],
    default: 'pending',
    index: true
  },
  
  reviewNotes: {
    type: String,
    default: null
  },
  
  reviewedAt: {
    type: Date,
    default: null
  },
  
  // Processing metadata
  processingTime: {
    type: Number,
    default: null
  },
  
  mlServiceVersion: {
    type: String,
    default: '1.0.0'
  },
  
  // Batch diagnosis grouping
  batchId: {
    type: String,
    default: null,
    index: true,
    required: false
  }
}, {
  timestamps: true,
  collection: 'tomato_diagnoses'
});

// Indexes for efficient queries
tomatoDiagnosisSchema.index({ userId: 1, timestamp: -1 });
tomatoDiagnosisSchema.index({ diseaseClass: 1, timestamp: -1 });
tomatoDiagnosisSchema.index({ reviewStatus: 1, timestamp: -1 });

// Batch diagnosis indexes
tomatoDiagnosisSchema.index({ batchId: 1 });
tomatoDiagnosisSchema.index({ userId: 1, batchId: 1 });
tomatoDiagnosisSchema.index({ batchId: 1, timestamp: 1 });

// Virtual for formatted timestamp
tomatoDiagnosisSchema.virtual('formattedTimestamp').get(function() {
  return this.timestamp.toLocaleString('vi-VN');
});

// Method to check if diagnosis needs review
tomatoDiagnosisSchema.methods.needsReview = function() {
  return this.confidence < 70 || 
         !this.isReliable || 
         this.reviewStatus === 'needs_review' ||
         (this.oodDetection && this.oodDetection.action !== 'ACCEPT') ||
         (this.qualityCheck && this.qualityCheck.action === 'REJECT');
};

// Static method to get user's diagnosis history
tomatoDiagnosisSchema.statics.getUserHistory = async function(userId, options = {}) {
  const {
    page = 1,
    limit = 10,
    diseaseClass = null,
    sortBy = 'timestamp',
    sortOrder = 'desc'
  } = options;
  
  const query = { userId };
  
  if (diseaseClass) {
    query.diseaseClass = diseaseClass;
  }
  
  const skip = (page - 1) * limit;
  const sort = { [sortBy]: sortOrder === 'desc' ? -1 : 1 };
  
  const [diagnoses, total] = await Promise.all([
    this.find(query)
      .sort(sort)
      .skip(skip)
      .limit(limit)
      .lean(),
    this.countDocuments(query)
  ]);
  
  return {
    diagnoses,
    pagination: {
      page,
      limit,
      total,
      pages: Math.ceil(total / limit)
    }
  };
};

// Static method to get statistics
tomatoDiagnosisSchema.statics.getStatistics = async function(userId = null) {
  const query = userId ? { userId } : {};
  
  const stats = await this.aggregate([
    { $match: query },
    {
      $group: {
        _id: '$diseaseClass',
        count: { $sum: 1 },
        avgConfidence: { $avg: '$confidence' }
      }
    },
    {
      $sort: { count: -1 }
    }
  ]);
  
  const total = await this.countDocuments(query);
  
  return {
    total,
    byDisease: stats
  };
};

const TomatoDiagnosis = mongoose.model('TomatoDiagnosis', tomatoDiagnosisSchema);

module.exports = TomatoDiagnosis;
