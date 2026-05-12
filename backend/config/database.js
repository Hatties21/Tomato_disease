/**
 * Database Configuration
 * 
 * MongoDB connection setup with support for both local and Atlas
 */

const mongoose = require('mongoose');

/**
 * Connect to MongoDB
 * 
 * Supports both local MongoDB and MongoDB Atlas
 * 
 * @param {string} mongoUri - MongoDB connection URI
 * @returns {Promise<mongoose.Connection>}
 */
async function connectDatabase(mongoUri) {
  try {
    // MongoDB connection options (Mongoose 6+ doesn't need useNewUrlParser and useUnifiedTopology)
    const options = {
      // Connection pool settings
      maxPoolSize: 10,
      minPoolSize: 2,
      
      // Timeout settings
      serverSelectionTimeoutMS: 5000,
      socketTimeoutMS: 45000,
      
      // Other settings
      autoIndex: true,
      family: 4 // Use IPv4
    };
    
    console.log('Connecting to MongoDB...');
    
    await mongoose.connect(mongoUri, options);
    
    console.log('✅ MongoDB connected successfully');
    console.log(`   Database: ${mongoose.connection.name}`);
    console.log(`   Host: ${mongoose.connection.host}`);
    
    // Handle connection events
    mongoose.connection.on('error', (err) => {
      console.error('❌ MongoDB connection error:', err);
    });
    
    mongoose.connection.on('disconnected', () => {
      console.warn('⚠️  MongoDB disconnected');
    });
    
    mongoose.connection.on('reconnected', () => {
      console.log('✅ MongoDB reconnected');
    });
    
    return mongoose.connection;
    
  } catch (error) {
    console.error('❌ MongoDB connection failed:', error.message);
    throw error;
  }
}

/**
 * Disconnect from MongoDB
 */
async function disconnectDatabase() {
  try {
    await mongoose.disconnect();
    console.log('MongoDB disconnected');
  } catch (error) {
    console.error('Error disconnecting from MongoDB:', error);
    throw error;
  }
}

/**
 * Check if database is connected
 * 
 * @returns {boolean}
 */
function isConnected() {
  return mongoose.connection.readyState === 1;
}

/**
 * Get connection status
 * 
 * @returns {string}
 */
function getConnectionStatus() {
  const states = {
    0: 'disconnected',
    1: 'connected',
    2: 'connecting',
    3: 'disconnecting'
  };
  
  return states[mongoose.connection.readyState] || 'unknown';
}

module.exports = {
  connectDatabase,
  disconnectDatabase,
  isConnected,
  getConnectionStatus,
  mongoose
};
