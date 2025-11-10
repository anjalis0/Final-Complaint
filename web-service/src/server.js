const express = require('express');
const cors = require('cors');
const bcrypt = require('bcrypt');
const { Pool } = require('pg');
const axios = require('axios');
const multer = require('multer');
const path = require('path');
const fs = require('fs');
const WebSocket = require('ws');

// Simple logger replacement with environment-based logging
const NODE_ENV = process.env.NODE_ENV || 'development';
const logger = {
  info: (msg) => console.log(`[INFO] ${msg}`),
  error: (msg, err) => console.error(`[ERROR] ${msg}`, err || ''),
  warn: (msg) => console.warn(`[WARN] ${msg}`),
  debug: (msg) => NODE_ENV === 'development' ? console.log(`[DEBUG] ${msg}`) : null
};

const app = express();

app.use(cors({
  origin: '*',
  credentials: true,
  methods: ['GET', 'POST', 'PUT', 'DELETE', 'OPTIONS'],
  allowedHeaders: ['Content-Type', 'Authorization']
}));
app.use(express.json());
app.use(express.urlencoded({ extended: true }));
app.use(express.static(path.join(__dirname, 'public')));
app.use('/uploads', express.static(path.join(__dirname, 'public/uploads')));

// Serve HTML files directly
app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'public/index.html'));
});

app.get('/login.html', (req, res) => {
  res.sendFile(path.join(__dirname, 'public/login.html'));
});

app.get('/signup.html', (req, res) => {
  res.sendFile(path.join(__dirname, 'public/signup.html'));
});

// Create uploads directory if it doesn't exist
const uploadsDir = path.join(__dirname, 'public/uploads');
if (!fs.existsSync(uploadsDir)) {
  fs.mkdirSync(uploadsDir, { recursive: true });
}

// Configure multer storage
const storage = multer.diskStorage({
  destination: function (req, file, cb) {
    cb(null, uploadsDir);
  },
  filename: function (req, file, cb) {
    const uniqueSuffix = Date.now() + '-' + Math.round(Math.random() * 1E9);
    cb(null, uniqueSuffix + path.extname(file.originalname));
  }
});

const upload = multer({ storage: storage });

// Single database pool for all data
const db = new Pool({
  user: 'postgres',
  host: 'localhost',
  database: 'complaints_db',
  password: 'anjali@12',
  port: 5432,
});

// Initialize database with all required tables
async function initializeDatabase() {
  try {
    logger.info('Initializing database...');
    
    // Create users table
    await db.query(`
      CREATE TABLE IF NOT EXISTS users (
        id SERIAL PRIMARY KEY,
        name VARCHAR(100) NOT NULL,
        student_id VARCHAR(8) UNIQUE NOT NULL,
        password VARCHAR(255) NOT NULL,
        email VARCHAR(100),
        role VARCHAR(20) DEFAULT 'student',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
      )
    `);
    logger.info('Users table initialized');
    
    // Create complaints table with foreign key to users
    await db.query(`
      CREATE TABLE IF NOT EXISTS complaints (
        id SERIAL PRIMARY KEY,
        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        title VARCHAR(255) NOT NULL,
        description TEXT NOT NULL,
        category VARCHAR(100) NOT NULL,
        status VARCHAR(50) NOT NULL DEFAULT 'pending',
        priority VARCHAR(50) NOT NULL DEFAULT 'medium',
        sentiment VARCHAR(50) DEFAULT 'neutral',
        admin_notes TEXT,
        attachment_path TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
      )
    `);
    logger.info('Complaints table initialized');
    
    // Create complaint status history table
    await db.query(`
      CREATE TABLE IF NOT EXISTS complaint_status_history (
        id SERIAL PRIMARY KEY,
        complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
        status VARCHAR(50) NOT NULL,
        admin_notes TEXT,
        created_at TIMESTAMP DEFAULT NOW(),
        timestamp TIMESTAMP DEFAULT NOW()
      )
    `);
    logger.info('Complaint status history table initialized');
    
    // Fix sequences to prevent primary key violations
    await db.query(`
      SELECT setval('users_id_seq', COALESCE((SELECT MAX(id) FROM users), 0) + 1, false);
    `);
    await db.query(`
      SELECT setval('complaints_id_seq', COALESCE((SELECT MAX(id) FROM complaints), 0) + 1, false);
    `);
    await db.query(`
      SELECT setval('complaint_status_history_id_seq', COALESCE((SELECT MAX(id) FROM complaint_status_history), 0) + 1, false);
    `);
    
    logger.info('Database initialized successfully');
    return true;
  } catch (err) {
    logger.error('Error initializing database:', err);
    return false;
  }
}

// Signup endpoint
app.post('/api/signup', async (req, res) => {
  logger.info('Signup attempt received:', { student_id: req.body.student_id });
  const { name, student_id, password, role = 'student' } = req.body;
  
  // Validate student_id format (college specific pattern)
  if (!student_id || !/^2023\d{4}$/.test(student_id)) {
    logger.warn('Invalid student ID format:', student_id);
    return res.status(400).json({ success: false, message: 'Invalid Student ID format. Must be 2023 followed by 4 digits.' });
  }

  // Validate role
  if (!['student', 'teacher', 'admin'].includes(role)) {
    logger.warn('Invalid role:', role);
    return res.status(400).json({ success: false, message: 'Invalid role. Must be either student, teacher, or admin.' });
  }
  
  try {
    const hash = await bcrypt.hash(password, 10);
    
    // Check if admin already exists when role is admin
    if (role === 'admin') {
      const adminCheck = await db.query('SELECT * FROM users WHERE role = $1', ['admin']);
      if (adminCheck.rows.length > 0) {
        logger.warn('Admin account already exists');
        return res.json({ success: false, message: 'Admin account already exists.' });
      }
    }

    await db.query(
      'INSERT INTO users (name, student_id, password, role) VALUES ($1, $2, $3, $4)',
      [name, student_id, hash, role]
    );
    logger.info('User created successfully:', { student_id, role });
    res.json({ success: true, message: 'Signup successful!' });
  } catch (err) {
    if (err.code === '23505') { // unique_violation
      logger.warn('Duplicate student ID:', student_id);
      return res.status(409).json({ success: false, message: 'Student ID already registered.' });
    } else {
      logger.error('Signup error:', err);
      return res.status(500).json({ success: false, message: 'Signup failed: ' + err.message });
    }
  }
});

// Login endpoint
app.post('/api/login', async (req, res) => {
  logger.info('Login attempt received:', { student_id: req.body.student_id });
  const { student_id, password } = req.body;
  
  // Validate student_id format
  if (!student_id || !/^2023\d{4}$/.test(student_id)) {
    logger.warn('Invalid student ID format:', student_id);
    return res.status(400).json({ success: false, message: 'Invalid Student ID format. Must be 2023 followed by 4 digits.' });
  }
  
  try {
    const result = await db.query('SELECT * FROM users WHERE student_id=$1', [student_id]);
    logger.info('Database query result:', { found: result.rows.length > 0 });
    
    const user = result.rows[0];
    if (user && await bcrypt.compare(password, user.password)) {
      logger.info('Password match successful for user:', { student_id: user.student_id, role: user.role });
      res.json({ 
        success: true, 
        name: user.name, 
        student_id: user.student_id,
        role: user.role || 'student'
      });
    } else {
      logger.warn('Login failed: Invalid credentials');
      return res.status(401).json({ success: false, message: 'Invalid credentials' });
    }
  } catch (err) {
    logger.error('Login error:', err);
    res.status(500).json({ success: false, message: 'Login failed: ' + err.message });
  }
});

// Submit complaint endpoint with ML analysis and file upload
app.post('/api/submit-complaint', upload.single('attachment'), async (req, res) => {
  logger.info('Received form data:', req.body);
  logger.info('Received file:', req.file);
  
  const { title, description, category, user_id, student_id } = req.body;
  
  // Use student_id if provided, otherwise use user_id
  const userIdentifier = student_id || user_id;
  
  // Validate required fields
  if (!title || !description || !userIdentifier) {
    return res.status(400).json({ success: false, message: 'Missing required fields: ' + 
      (!title ? 'title ' : '') + 
      (!description ? 'description ' : '') + 
      (!userIdentifier ? 'user_id/student_id' : '') });
  }
  
  // Set default category if not provided
  const finalCategory = category || 'General';
  
  // Get the actual user ID from the database using student_id
  let userId;
  try {
    logger.info(`Looking up user with student_id: ${userIdentifier}`);
    const userResult = await db.query('SELECT id FROM users WHERE student_id=$1', [userIdentifier]);
    logger.info(`User lookup result: ${JSON.stringify(userResult.rows)}`);
    if (userResult.rows.length === 0) {
      return res.status(404).json({ success: false, message: 'User not found' });
    }
    userId = userResult.rows[0].id;
  } catch (userErr) {
    logger.error('Error finding user:', userErr);
    return res.status(500).json({ success: false, message: `Failed to find user: ${userErr.message}` });
  }
  
  try {
    // Analyze the complaint using ML service
    let sentiment = 'neutral';
    let priority = 'medium';
    
    try {
      const mlResponse = await axios.post('http://localhost:8000/predict', {
        text: `${title} ${description}`
      }, { timeout: 5000 });
      console.log('ML Response:', mlResponse.data);
      if (mlResponse.data.sentiment) {
        sentiment = mlResponse.data.sentiment;
      }
      if (mlResponse.data.priority) {
        priority = mlResponse.data.priority;
      }
    } catch (mlError) {
      logger.warn('ML service unavailable, using default values:', mlError.message);
    }
    
    // Get file attachment path if uploaded
    let attachment_path = null;
    if (req.file) {
      attachment_path = '/uploads/' + req.file.filename;
      logger.info('Attachment path saved to database:', attachment_path);
    }
    
    // Insert complaint into database
    const result = await db.query(
      'INSERT INTO complaints (user_id, title, description, category, sentiment, priority, status, attachment_path, created_at, updated_at) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, NOW(), NOW()) RETURNING *',
      [userId, title, description, finalCategory, sentiment, priority, 'pending', attachment_path]
    );
    
    logger.info('Complaint inserted successfully:', result.rows[0]);
    
    // Insert initial status history
    const historyResult = await db.query(
      'INSERT INTO complaint_status_history (complaint_id, status) VALUES ($1, $2) RETURNING id',
      [result.rows[0].id, 'pending']
    );
    
    logger.info('Status history entry created:', historyResult.rows[0]);
    
    // Create response object
    const responseObj = { 
      success: true, 
      message: 'Complaint submitted successfully!',
      complaint: result.rows[0],
      complaint_id: result.rows[0].id,
      analysis: {
        sentiment,
        priority
      }
    };
    
    // Add attachment information if a file was uploaded
    if (attachment_path) {
      responseObj.attachment_path = attachment_path;
      const serverUrl = req.protocol + '://' + req.get('host');
      responseObj.attachment_url = serverUrl + attachment_path;
    }
    
    res.json(responseObj);
  } catch (err) {
    logger.error('Error submitting complaint:', err);
    res.status(500).json({ success: false, message: `Failed to submit complaint: ${err.message}` });
  }
});

// Get complaints endpoint
app.get('/api/complaints', async (req, res) => {
  const { user_id, role, since } = req.query;
  
  try {
    let complaintsQuery;
    let complaintsParams = [];
    let paramIndex = 1;
    
    // Base query with JOIN to get user information
    let baseQuery = `
      SELECT 
        c.*,
        u.name as user_name,
        u.student_id
      FROM complaints c
      JOIN users u ON c.user_id = u.id
    `;
    
    // Add conditions
    let conditions = [];
    
    // Filter by user_id for non-admin users
    if (role !== 'admin' && user_id) {
      conditions.push(`c.user_id = $${paramIndex++}`);
      complaintsParams.push(user_id);
    }
    
    // Filter by timestamp if 'since' parameter is provided
    if (since) {
      console.log('Filtering complaints since:', since);
      conditions.push(`c.created_at > $${paramIndex++}::timestamp`);
      complaintsParams.push(since);
    }
    
    // Add WHERE clause if there are conditions
    if (conditions.length > 0) {
      baseQuery += ' WHERE ' + conditions.join(' AND ');
    }
    
    // Add ordering by priority and creation date
    complaintsQuery = baseQuery + ` ORDER BY 
      CASE 
        WHEN c.priority = 'high' THEN 1 
        WHEN c.priority = 'medium' THEN 2 
        WHEN c.priority = 'low' THEN 3 
        ELSE 4 
      END, 
      c.created_at DESC`;
    
    logger.debug(`Executing complaints query: ${complaintsQuery}`);
    logger.debug(`Query parameters: ${JSON.stringify(complaintsParams)}`);
    
    const result = await db.query(complaintsQuery, complaintsParams);
    const complaints = result.rows;
    logger.info(`Found ${complaints.length} complaints`);
    
    // Get server URL for attachment paths
    const serverUrl = req.protocol + '://' + req.get('host');
    
    // Add attachment URLs
    const completeComplaints = complaints.map(complaint => {
      const completeComplaint = { ...complaint };
      
      if (complaint.attachment_path) {
        completeComplaint.attachment_url = serverUrl + complaint.attachment_path;
      }
      
      return completeComplaint;
    });
    
    res.json({ success: true, complaints: completeComplaints });
  } catch (err) {
    logger.error(`Error fetching complaints: ${err.message}`);
    res.status(500).json({ success: false, message: 'Failed to fetch complaints.' });
  }
});

// Get a specific complaint endpoint
app.get('/api/complaints/:id', async (req, res) => {
  const { id } = req.params;
  
  try {
    // Get the complaint with user information
    const complaintResult = await db.query(
      `SELECT 
        c.*,
        u.name as user_name,
        u.student_id
      FROM complaints c
      JOIN users u ON c.user_id = u.id
      WHERE c.id = $1`,
      [id]
    );
    
    if (complaintResult.rows.length === 0) {
      return res.status(404).json({ success: false, message: 'Complaint not found' });
    }
    
    const complaint = complaintResult.rows[0];
    
    // Get status history
    const historyResult = await db.query(
      'SELECT status, admin_notes as note, timestamp FROM complaint_status_history WHERE complaint_id = $1 ORDER BY timestamp ASC',
      [id]
    );
    complaint.status_history = historyResult.rows;
    
    // Add attachment URL if attachment path exists
    if (complaint.attachment_path) {
      const serverUrl = req.protocol + '://' + req.get('host');
      complaint.attachment_url = serverUrl + complaint.attachment_path;
    }
    
    res.json({ success: true, complaint });
  } catch (err) {
    logger.error(`Error retrieving complaint: ${err.message}`);
    res.status(500).json({ success: false, message: 'Failed to retrieve complaint' });
  }
});

// Update complaint status endpoint (admin only)
app.put('/api/complaints/:id/status', async (req, res) => {
  const { id } = req.params;
  const { status, admin_notes } = req.body;
  
  try {
    // Start a transaction
    await db.query('BEGIN');
    
    // Get the user_id for the complaint
    const userIdResult = await db.query(
      'SELECT user_id FROM complaints WHERE id = $1',
      [id]
    );
    
    if (userIdResult.rows.length === 0) {
      await db.query('ROLLBACK');
      return res.status(404).json({ success: false, message: 'Complaint not found.' });
    }
    
    const userId = userIdResult.rows[0].user_id;
    
    // Update the complaint status
    const result = await db.query(
      'UPDATE complaints SET status = $1, admin_notes = $2, updated_at = NOW() WHERE id = $3 RETURNING *',
      [status, admin_notes, id]
    );
    
    // Add entry to status history table
    await db.query(
      'INSERT INTO complaint_status_history (complaint_id, status, admin_notes, timestamp) VALUES ($1, $2, $3, NOW())',
      [id, status, admin_notes]
    );
    
    // Commit the transaction
    await db.query('COMMIT');
    
    // Broadcast the status update via WebSocket
    broadcastStatusUpdate(id, status, userId);
    
    res.json({ 
      success: true, 
      message: 'Complaint status updated successfully!',
      complaint: result.rows[0]
    });
  } catch (err) {
    await db.query('ROLLBACK');
    logger.error(`Error updating complaint status: ${err.message}`);
    res.status(500).json({ success: false, message: 'Failed to update complaint status.' });
  }
});

// Get user by student_id endpoint
app.get('/api/user', async (req, res) => {
  const { student_id } = req.query;
  
  try {
    const result = await db.query('SELECT * FROM users WHERE student_id = $1', [student_id]);
    
    if (result.rows.length === 0) {
      return res.status(404).json({ success: false, message: 'User not found.' });
    }
    
    res.json({ 
      success: true, 
      user: result.rows[0]
    });
  } catch (err) {
    logger.error(`Error fetching user: ${err.message}`);
    res.status(500).json({ success: false, message: 'Failed to fetch user.' });
  }
});

// Get all users endpoint (admin only)
app.get('/api/users', async (req, res) => {
  try {
    const result = await db.query('SELECT id, name, student_id, role, created_at FROM users ORDER BY id');
    
    res.json({ 
      success: true, 
      users: result.rows
    });
  } catch (err) {
    logger.error('Error fetching users:', err);
    res.status(500).json({ success: false, message: 'Failed to fetch users.' });
  }
});

// Update user endpoint (admin only)
app.put('/api/users/:id', async (req, res) => {
  try {
    const { id } = req.params;
    const { name, student_id, role, password } = req.body;
    
    if (!id || isNaN(parseInt(id))) {
      return res.status(400).json({ success: false, message: 'Invalid user ID' });
    }

    let query = 'UPDATE users SET ';
    const queryParams = [];
    const updates = [];
    let paramCounter = 1;

    if (name) {
      updates.push(`name = $${paramCounter}`);
      queryParams.push(name);
      paramCounter++;
    }

    if (student_id) {
      updates.push(`student_id = $${paramCounter}`);
      queryParams.push(student_id);
      paramCounter++;
    }

    if (role) {
      updates.push(`role = $${paramCounter}`);
      queryParams.push(role);
      paramCounter++;
    }

    if (password) {
      const hashedPassword = await bcrypt.hash(password, 10);
      updates.push(`password = $${paramCounter}`);
      queryParams.push(hashedPassword);
      paramCounter++;
    }

    if (updates.length === 0) {
      return res.status(400).json({ success: false, message: 'No fields to update' });
    }

    query += updates.join(', ');
    query += ` WHERE id = $${paramCounter} RETURNING id, name, student_id, role`;
    queryParams.push(id);

    const result = await db.query(query, queryParams);

    if (result.rows.length === 0) {
      return res.status(404).json({ success: false, message: 'User not found' });
    }

    res.json({ success: true, user: result.rows[0] });
  } catch (error) {
    console.error('Error updating user:', error);
    res.status(500).json({ success: false, message: 'Server error' });
  }
});

// Reset user password endpoint (admin only)
app.put('/api/users/:id/reset-password', async (req, res) => {
  try {
    const { id } = req.params;
    const { password } = req.body;

    if (!password) {
      return res.status(400).json({ success: false, message: 'Password is required' });
    }

    const hashedPassword = await bcrypt.hash(password, 10);

    const result = await db.query(
      'UPDATE users SET password = $1 WHERE id = $2 RETURNING id, name',
      [hashedPassword, id]
    );

    if (result.rows.length === 0) {
      return res.status(404).json({ success: false, message: 'User not found' });
    }

    res.json({ success: true, message: 'Password reset successfully' });
  } catch (error) {
    console.error('Error resetting password:', error);
    res.status(500).json({ success: false, message: 'Server error' });
  }
});

// Delete user endpoint (admin only)
app.delete('/api/users/:id', async (req, res) => {
  try {
    const { id } = req.params;
    
    if (!id || isNaN(parseInt(id))) {
      return res.status(400).json({ success: false, message: 'Invalid user ID' });
    }
    
    // Delete the user (complaints will be deleted automatically due to CASCADE)
    const result = await db.query('DELETE FROM users WHERE id = $1 RETURNING id, name', [id]);

    if (result.rows.length === 0) {
      return res.status(404).json({ success: false, message: 'User not found' });
    }

    res.json({ success: true, message: 'User deleted successfully' });
  } catch (error) {
    console.error('Error deleting user:', error);
    res.status(500).json({ success: false, message: 'Server error' });
  }
});

// Get complaint statistics endpoint
app.get('/api/stats', async (req, res) => {
  try {
    const totalComplaints = await db.query('SELECT COUNT(*) FROM complaints');
    const totalUsers = await db.query('SELECT COUNT(*) FROM users WHERE role != \'admin\'');
    const pendingComplaints = await db.query('SELECT COUNT(*) FROM complaints WHERE status = \'pending\'');
    const resolvedComplaints = await db.query('SELECT COUNT(*) FROM complaints WHERE status = \'resolved\'');
    
    res.json({
      success: true,
      stats: {
        totalComplaints: parseInt(totalComplaints.rows[0].count),
        totalUsers: parseInt(totalUsers.rows[0].count),
        pendingComplaints: parseInt(pendingComplaints.rows[0].count),
        resolvedComplaints: parseInt(resolvedComplaints.rows[0].count)
      }
    });
  } catch (err) {
    console.error('Error fetching statistics:', err);
    res.status(500).json({ success: false, message: 'Failed to fetch statistics.' });
  }
});

// Delete complaint endpoint (admin only)
app.delete('/api/complaints/:id', async (req, res) => {
  const { id } = req.params;
  
  if (!id || isNaN(parseInt(id))) {
    return res.status(400).json({ success: false, message: 'Invalid complaint ID' });
  }
  
  try {
    await db.query('BEGIN');
    
    // Delete the complaint (status history will be deleted automatically due to CASCADE)
    const result = await db.query('DELETE FROM complaints WHERE id = $1 RETURNING id', [id]);
    
    if (result.rows.length === 0) {
      await db.query('ROLLBACK');
      return res.status(404).json({ success: false, message: 'Complaint not found' });
    }
    
    await db.query('COMMIT');
    
    res.json({ success: true, message: 'Complaint deleted successfully' });
  } catch (err) {
    await db.query('ROLLBACK');
    console.error('Error deleting complaint:', err);
    res.status(500).json({ success: false, message: 'Failed to delete complaint' });
  }
});

// Track complaint endpoint
app.get('/api/complaints/:id/track', async (req, res) => {
  const { id } = req.params;
  const { student_id } = req.query;
  
  if (!id || isNaN(parseInt(id))) {
    return res.status(400).json({ success: false, message: 'Invalid complaint ID' });
  }
  
  if (!student_id) {
    return res.status(400).json({ success: false, message: 'Student ID is required' });
  }
  
  try {
    // Get the user ID from student_id
    const userResult = await db.query('SELECT id FROM users WHERE student_id = $1', [student_id]);
    
    if (userResult.rows.length === 0) {
      return res.status(404).json({ success: false, message: 'User not found' });
    }
    
    const userId = userResult.rows[0].id;
    
    // Get the complaint with user information
    const complaintResult = await db.query(
      `SELECT 
        c.*,
        u.name as user_name,
        u.student_id
      FROM complaints c
      JOIN users u ON c.user_id = u.id
      WHERE c.id = $1`,
      [id]
    );
    
    if (complaintResult.rows.length === 0) {
      return res.status(404).json({ success: false, message: 'Complaint not found' });
    }
    
    const complaint = complaintResult.rows[0];
    
    // Check if the user is authorized to view this complaint
    if (complaint.user_id.toString() !== userId.toString()) {
      return res.status(403).json({ success: false, message: 'You are not authorized to view this complaint' });
    }
    
    // Get status history
    const historyResult = await db.query(
      'SELECT status, admin_notes as note, created_at as timestamp FROM complaint_status_history WHERE complaint_id = $1 ORDER BY created_at ASC',
      [id]
    );
    complaint.status_history = historyResult.rows;
    
    // Add attachment URL if attachment path exists
    if (complaint.attachment_path) {
      const serverUrl = req.protocol + '://' + req.get('host');
      complaint.attachment_url = serverUrl + complaint.attachment_path;
    }
    
    res.json({ success: true, complaint });
  } catch (err) {
    console.error('Error tracking complaint:', err);
    res.status(500).json({ success: false, message: 'Failed to track complaint' });
  }
});

// Update complaint admin notes endpoint
app.put('/api/complaints/:id/notes', async (req, res) => {
  try {
    const { id } = req.params;
    const { admin_notes } = req.body;
    
    if (!id || isNaN(parseInt(id))) {
      return res.status(400).json({ success: false, message: 'Invalid complaint ID' });
    }
    
    const result = await db.query(
      'UPDATE complaints SET admin_notes = $1, updated_at = NOW() WHERE id = $2 RETURNING id',
      [admin_notes, id]
    );
    
    if (result.rows.length === 0) {
      return res.status(404).json({ success: false, message: 'Complaint not found' });
    }
    
    res.json({ success: true, message: 'Admin notes updated successfully' });
  } catch (error) {
    console.error('Error updating admin notes:', error);
    res.status(500).json({ success: false, message: 'Server error' });
  }
});

// WebSocket server for real-time updates
let wss;

function initializeWebSocketServer() {
  try {
    wss = new WebSocket.Server({ port: 3001 });
    logger.info('WebSocket server started on port 3001');
    
    wss.on('connection', (ws) => {
      logger.info('New WebSocket connection established');
      ws.isAlive = true;
      
      ws.on('message', (message) => {
        try {
          logger.debug('WebSocket message received:', message.toString());
          const data = JSON.parse(message);
          
          // Handle authentication
          if (data.type === 'auth') {
            ws.userId = data.userId;
            ws.role = data.role;
            logger.debug(`WebSocket authenticated: ${ws.role} ${ws.userId}`);
          }
          
          // Handle subscription to specific complaint updates
          if (data.type === 'subscribe' && data.complaintId) {
            ws.complaintId = data.complaintId;
            logger.debug(`Client subscribed to updates for complaint: ${data.complaintId}`);
          }
          
          // Handle ping messages to keep connection alive
          if (data.type === 'ping') {
            ws.isAlive = true;
            ws.send(JSON.stringify({ type: 'pong' }));
          }
        } catch (err) {
          logger.error('Error processing WebSocket message:', err);
        }
      });
      
      ws.on('close', () => {
        logger.debug('WebSocket connection closed');
        ws.isAlive = false;
      });
      
      ws.on('error', (error) => {
        logger.error('WebSocket client error:', error);
      });
      
      // Send initial connection confirmation
      ws.send(JSON.stringify({ 
        type: 'connection_established',
        timestamp: new Date().toISOString()
      }));
    });
    
    wss.on('error', (error) => {
      logger.error('WebSocket server error:', error);
    });
    
    // Set up a heartbeat interval to detect dead connections
    const interval = setInterval(() => {
      wss.clients.forEach((ws) => {
        if (ws.isAlive === false) {
          logger.debug('Terminating inactive WebSocket connection');
          return ws.terminate();
        }
        
        ws.isAlive = false;
        ws.send(JSON.stringify({ type: 'heartbeat' }));
      });
    }, 30000); // Check every 30 seconds
    
    wss.on('close', () => {
      clearInterval(interval);
    });
  } catch (error) {
    if (error.code === 'EADDRINUSE') {
      logger.warn('Port 3001 is already in use. WebSocket server not started.');
      logger.info('Application will continue without WebSocket functionality.');
    } else {
      logger.error('Failed to start WebSocket server:', error);
    }
  }
}

// Function to broadcast status updates to connected clients
function broadcastStatusUpdate(complaintId, status, userId) {
  if (!wss) return;
  
  logger.info(`Broadcasting status update for complaint ${complaintId} to user ${userId} and admins. Status: ${status}`);
  
  wss.clients.forEach((client) => {
    if (client.readyState === WebSocket.OPEN) {
      logger.debug(`Checking client: userId=${client.userId}, role=${client.role}`);
      
      if (client.userId === userId.toString() || client.role === 'admin') {
        logger.debug(`Sending status update to client: ${client.userId || 'unknown'} (${client.role || 'unknown role'})`);
        client.send(JSON.stringify({
          type: 'status_update',
          complaint: {
            id: complaintId,
            status: status,
            updated_at: new Date().toISOString()
          }
        }));
      }
    }
  });
}

// Error handling middleware
app.use((err, req, res, next) => {
  console.error('Unhandled error:', err.stack);
  res.status(500).json({ success: false, message: 'Internal server error' });
});

// Handle 404 errors
app.use((req, res) => {
  res.status(404).json({ success: false, message: 'Not found' });
});

// Start the server
async function startServer() {
  try {
    // Initialize the database
    const dbInitialized = await initializeDatabase();
    if (!dbInitialized) {
      throw new Error('Failed to initialize database');
    }
    
    // Start the HTTP server
    app.listen(3000, () => {
      logger.info('Server running on port 3000');
    });
    
    // Initialize WebSocket server
    initializeWebSocketServer();
  } catch (err) {
    logger.error('Server initialization error:', err);
    process.exit(1);
  }
}

startServer();