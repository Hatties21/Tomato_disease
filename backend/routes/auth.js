/**
 * Authentication Routes
 * 
 * POST /api/auth/register - Đăng ký tài khoản mới
 * POST /api/auth/login    - Đăng nhập
 * GET  /api/auth/me       - Lấy thông tin user hiện tại
 */

const express = require('express');
const router = express.Router();
const User = require('../models/User');
const { verifyToken, generateToken } = require('../middleware/auth');
const { logger } = require('../logging/winston_logger');

/**
 * POST /api/auth/register
 */
router.post('/register', async (req, res) => {
  try {
    const { name, email, password } = req.body;

    // Validate input
    if (!name || !email || !password) {
      return res.status(400).json({
        success: false,
        error: {
          code: 'VALIDATION_ERROR',
          message: 'Vui lòng điền đầy đủ họ tên, email và mật khẩu'
        }
      });
    }

    if (password.length < 6) {
      return res.status(400).json({
        success: false,
        error: {
          code: 'VALIDATION_ERROR',
          message: 'Mật khẩu phải có ít nhất 6 ký tự'
        }
      });
    }

    // Check if email already exists
    const existingUser = await User.findOne({ email: email.toLowerCase() });
    if (existingUser) {
      return res.status(409).json({
        success: false,
        error: {
          code: 'EMAIL_EXISTS',
          message: 'Email này đã được đăng ký'
        }
      });
    }

    // Create user
    const user = await User.create({ name, email, password });
    const token = generateToken(user._id);

    logger.info('New user registered', { email: user.email, userId: user._id });

    res.status(201).json({
      success: true,
      message: 'Đăng ký thành công',
      data: {
        user: user.toPublicJSON(),
        token
      }
    });

  } catch (err) {
    logger.error('Register error:', err);

    // Mongoose validation error
    if (err.name === 'ValidationError') {
      const messages = Object.values(err.errors).map(e => e.message);
      return res.status(400).json({
        success: false,
        error: {
          code: 'VALIDATION_ERROR',
          message: messages.join('. ')
        }
      });
    }

    res.status(500).json({
      success: false,
      error: {
        code: 'SERVER_ERROR',
        message: 'Lỗi server khi đăng ký',
        details: err.message
      }
    });
  }
});

/**
 * POST /api/auth/login
 */
router.post('/login', async (req, res) => {
  try {
    const { email, password } = req.body;

    if (!email || !password) {
      return res.status(400).json({
        success: false,
        error: {
          code: 'VALIDATION_ERROR',
          message: 'Vui lòng nhập email và mật khẩu'
        }
      });
    }

    // Find user with password field
    const user = await User.findOne({ email: email.toLowerCase() }).select('+password');
    if (!user) {
      return res.status(401).json({
        success: false,
        error: {
          code: 'INVALID_CREDENTIALS',
          message: 'Email hoặc mật khẩu không đúng'
        }
      });
    }

    // Check password
    const isMatch = await user.comparePassword(password);
    if (!isMatch) {
      return res.status(401).json({
        success: false,
        error: {
          code: 'INVALID_CREDENTIALS',
          message: 'Email hoặc mật khẩu không đúng'
        }
      });
    }

    const token = generateToken(user._id);

    logger.info('User logged in', { email: user.email, userId: user._id });

    res.json({
      success: true,
      message: 'Đăng nhập thành công',
      data: {
        user: user.toPublicJSON(),
        token
      }
    });

  } catch (err) {
    logger.error('Login error:', err);
    res.status(500).json({
      success: false,
      error: {
        code: 'SERVER_ERROR',
        message: 'Lỗi server khi đăng nhập'
      }
    });
  }
});

/**
 * GET /api/auth/me
 */
router.get('/me', verifyToken, async (req, res) => {
  res.json({
    success: true,
    data: {
      user: req.user.toPublicJSON()
    }
  });
});

module.exports = router;
