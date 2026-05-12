/**
 * Tomato Recommendation Model
 * 
 * Mongoose schema for storing tomato disease recommendations
 * 
 * Requirements: 5.1
 */

const mongoose = require('mongoose');

const tomatoRecommendationSchema = new mongoose.Schema({
  // Disease class (unique identifier)
  diseaseClass: {
    type: String,
    required: true,
    unique: true,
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
    ]
  },
  
  // Disease names
  nameVi: {
    type: String,
    required: true
  },
  
  nameEn: {
    type: String,
    required: true
  },
  
  // Recommendation content (all in Vietnamese)
  symptoms: {
    type: String,
    required: true
  },
  
  cause: {
    type: String,
    required: true
  },
  
  treatment: {
    type: String,
    required: true
  },
  
  prevention: {
    type: String,
    required: true
  },
  
  // Optional fields
  references: [{
    title: String,
    url: String,
    source: String
  }],
  
  // Metadata
  updatedAt: {
    type: Date,
    default: Date.now
  },
  
  updatedBy: {
    type: String,
    default: 'system'
  },
  
  version: {
    type: Number,
    default: 1
  }
}, {
  timestamps: true,
  collection: 'tomato_recommendations'
});

// Index on diseaseClass for fast lookup
tomatoRecommendationSchema.index({ diseaseClass: 1 }, { unique: true });

// Static method to get recommendation by disease class
tomatoRecommendationSchema.statics.getByDiseaseClass = async function(diseaseClass) {
  return await this.findOne({ diseaseClass }).lean();
};

// Static method to get all recommendations
tomatoRecommendationSchema.statics.getAllRecommendations = async function() {
  return await this.find({}).sort({ diseaseClass: 1 }).lean();
};

// Method to update recommendation
tomatoRecommendationSchema.methods.updateRecommendation = async function(updates, updatedBy = 'system') {
  Object.assign(this, updates);
  this.updatedAt = new Date();
  this.updatedBy = updatedBy;
  this.version += 1;
  return await this.save();
};

const TomatoRecommendation = mongoose.model('TomatoRecommendation', tomatoRecommendationSchema);

module.exports = TomatoRecommendation;
