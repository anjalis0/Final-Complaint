// Test for server.js 

const chai = require('chai');
const expect = chai.expect;
const request = require('supertest');
const fs = require('fs');
const path = require('path');

// Import your Express app (adjust the export if needed)
const app = require('./server');  // ✅ same folder

 // Make sure server.js exports `app` instead of calling app.listen()

describe('Complaint Management API Tests', function () {
  this.timeout(10000); // Increase timeout due to DB operations

  // Basic API health check
  it('should return 404 for unknown routes', async () => {
    const res = await request(app).get('/nonexistent');
    expect(res.status).to.equal(404);
    expect(res.body).to.have.property('message', 'Not found');
  });

  // --- Signup Tests ---
  it('should fail signup with invalid student ID', async () => {
    const res = await request(app)
      .post('/api/signup')
      .send({ name: 'Test User', student_id: '12345', password: 'pass123' });
    expect(res.status).to.equal(400);
    expect(res.body.success).to.be.false;
  });

  // --- Login Tests ---
  it('should fail login for invalid credentials', async () => {
    const res = await request(app)
      .post('/api/login')
      .send({ student_id: '20230000', password: 'wrongpass' });
    expect(res.status).to.be.oneOf([400, 401]);
  });

  // --- Complaint Submission Tests ---
  it('should fail to submit complaint when fields are missing', async () => {
    const res = await request(app)
      .post('/api/submit-complaint')
      .send({ title: '', description: '' });
    expect(res.status).to.equal(400);
  });

  // --- Get Complaints ---
  it('should return complaints array', async () => {
    const res = await request(app)
      .get('/api/complaints')
      .query({ role: 'admin' });
    expect(res.status).to.equal(200);
    expect(res.body).to.have.property('complaints');
    expect(res.body.complaints).to.be.an('array');
  });

  // --- Stats ---
  it('should return system statistics', async () => {
    const res = await request(app)
      .get('/api/stats');
    expect(res.status).to.equal(200);
    expect(res.body).to.have.property('stats');
  });
});


