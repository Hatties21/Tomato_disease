/**
 * Script to create an admin account
 * Usage: node seed-admin.js
 */

require('dotenv').config();
const mongoose = require('mongoose');
const bcrypt = require('bcrypt');

// Connect to MongoDB
mongoose.connect(process.env.MONGO_URI || 'mongodb://localhost:27017/medical_db', {
  useNewUrlParser: true,
  useUnifiedTopology: true
});

// User Schema (same as in server.js)
const User = mongoose.model('User', new mongoose.Schema({
  username: { type: String, unique: true },
  password: String,
  name: String,
  role: { 
    type: String, 
    enum: ['patient', 'doctor', 'admin'], 
    default: 'patient' 
  },
  email: String,
  phone: String,
  dateOfBirth: Date,
  gender: { type: String, enum: ['male', 'female', 'other'] },
  address: String,
  specialization: String,
  licenseNumber: String,
  assignedPatients: [{ type: mongoose.Schema.Types.ObjectId, ref: 'Patient' }],
  isActive: { type: Boolean, default: true },
  isVerified: { type: Boolean, default: false },
  lastLogin: Date
}, { timestamps: true }));

async function createAdmin() {
  try {
    console.log('🔍 Checking for existing admin account...');
    
    // Check if admin already exists
    const existingAdmin = await User.findOne({ role: 'admin' });
    if (existingAdmin) {
      console.log('✅ Admin account already exists:');
      console.log(`   Username: ${existingAdmin.username}`);
      console.log(`   Name: ${existingAdmin.name}`);
      console.log(`   Email: ${existingAdmin.email || 'N/A'}`);
      
      const readline = require('readline').createInterface({
        input: process.stdin,
        output: process.stdout
      });
      
      readline.question('\n⚠️  Do you want to create another admin? (yes/no): ', async (answer) => {
        readline.close();
        if (answer.toLowerCase() !== 'yes' && answer.toLowerCase() !== 'y') {
          console.log('❌ Cancelled. Exiting...');
          process.exit(0);
        }
        await promptAndCreate();
      });
    } else {
      console.log('❌ No admin account found. Creating new admin...\n');
      await promptAndCreate();
    }
  } catch (error) {
    console.error('❌ Error:', error.message);
    process.exit(1);
  }
}

async function promptAndCreate() {
  const readline = require('readline').createInterface({
    input: process.stdin,
    output: process.stdout
  });

  const prompt = (question) => new Promise((resolve) => {
    readline.question(question, resolve);
  });

  try {
    console.log('📝 Enter admin account details:\n');
    
    const username = await prompt('Username (e.g., admin): ');
    if (!username) {
      console.log('❌ Username is required!');
      process.exit(1);
    }
    
    // Check if username already exists
    const existingUser = await User.findOne({ username });
    if (existingUser) {
      console.log('❌ Username already exists! Please choose another username.');
      readline.close();
      process.exit(1);
    }
    
    const password = await prompt('Password (min 6 characters): ');
    if (!password || password.length < 6) {
      console.log('❌ Password must be at least 6 characters!');
      readline.close();
      process.exit(1);
    }
    
    const name = await prompt('Full Name (e.g., Admin Nguyen): ');
    if (!name) {
      console.log('❌ Name is required!');
      readline.close();
      process.exit(1);
    }
    
    const email = await prompt('Email (optional): ');
    const phone = await prompt('Phone (optional): ');
    
    readline.close();
    
    console.log('\n🔐 Creating admin account...');
    
    // Hash password
    const hashedPassword = await bcrypt.hash(password, 10);
    
    // Create admin user
    const admin = await User.create({
      username,
      password: hashedPassword,
      name,
      email: email || undefined,
      phone: phone || undefined,
      role: 'admin',
      isActive: true,
      isVerified: true // Admin is pre-verified
    });
    
    console.log('\n✅ Admin account created successfully!');
    console.log('═══════════════════════════════════════');
    console.log(`Username: ${admin.username}`);
    console.log(`Name: ${admin.name}`);
    console.log(`Email: ${admin.email || 'N/A'}`);
    console.log(`Phone: ${admin.phone || 'N/A'}`);
    console.log(`Role: ${admin.role}`);
    console.log('═══════════════════════════════════════');
    console.log('\n💡 You can now login with these credentials.');
    
    process.exit(0);
  } catch (error) {
    console.error('❌ Error creating admin:', error.message);
    readline.close();
    process.exit(1);
  }
}

// Connect to database and create admin
mongoose.connection.once('open', () => {
  console.log('✅ Connected to MongoDB\n');
  createAdmin();
});

mongoose.connection.on('error', (err) => {
  console.error('❌ MongoDB connection error:', err);
  process.exit(1);
});
