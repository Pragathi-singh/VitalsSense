import axios from 'axios'

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api'

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 10000,
  headers: {
    'Content-Type': 'application/json',
  },
})

// Request interceptor
api.interceptors.request.use(
  (config) => {
    const token = localStorage.getItem('authToken')
    if (token) {
      config.headers.Authorization = `Bearer ${token}`
    }
    return config
  },
  (error) => Promise.reject(error),
)

// Response interceptor
api.interceptors.response.use(
  (response) => response.data,
  (error) => {
    console.error('API Error:', error.response?.data || error.message)
    return Promise.reject(error.response?.data || error.message)
  },
)

// Health/Status endpoints
export const healthAPI = {
  getStatus: () => api.get('/health'),
  getInfo: () => api.get('/info'),
  getSystemStatus: () => api.get('/system-status'),
}

// Prediction endpoints
export const predictionAPI = {
  predictBPM: (payload) => api.post('/predict', payload),
  startSession: (userId) => api.post(`/start-session?user_id=${userId}`),
  endSession: (sessionId) => api.post(`/end-session?session_id=${sessionId}`),
  getHistory: (sessionId) => api.get(`/history/${sessionId}`),
}

// Session endpoints
export const sessionsAPI = {
  getSessions: (params) => api.get('/sessions', { params }),
  getSession: (id) => api.get(`/sessions/${id}`),
  deleteSession: (id) => api.delete(`/sessions/${id}`),
}

// Analytics endpoints
export const analyticsAPI = {
  getBPMTrends: (sessionId) => api.get('/analytics/trends', { params: { session_id: sessionId } }),
  getStatistics: (sessionId) => api.get('/analytics/statistics', { params: { session_id: sessionId } }),
  getSignalQuality: (sessionId) => api.get('/analytics/signal-quality', { params: { session_id: sessionId } }),
}

// Insights endpoints
export const insightsAPI = {
  getSessionInsights: (sessionId) => api.get(`/insights/${sessionId}`),
  analyzeData: (payload) => api.post('/insights/analyze', payload),
}

// Diagnostics endpoints
export const diagnosticsAPI = {
  getSystemStatus: () => api.get('/system-status'),
  getInferenceDiags: () => api.get('/diagnostics/inference'),
  getDatabaseDiags: () => api.get('/diagnostics/database'),
  getAllDiags: () => api.get('/diagnostics/all'),
}

// Mock user endpoints for stub profiles
export const userAPI = {
  getProfile: () => Promise.resolve({
    id: 'user1',
    name: 'John Doe',
    email: 'john@example.com',
    age: 35,
    gender: 'M',
    baselineHR: 72,
    healthGoals: 'Maintain cardiovascular fitness'
  }),
  updateProfile: (payload) => Promise.resolve({ success: true }),
  getSettings: () => Promise.resolve({
    hardwareInput: 'USB Camera',
    calibrationMode: 'Auto',
    notificationsEnabled: true,
    dataCollectionEnabled: true
  }),
  updateSettings: (payload) => Promise.resolve({ success: true }),
}

// Mock reports endpoints
export const reportsAPI = {
  generateReport: (payload) => Promise.resolve({
    report_id: 'report_' + Date.now(),
    status: 'generating',
    estimated_time: '5 seconds'
  }),
  getReports: (params) => Promise.resolve({
    reports: [
      {
        id: 'rpt1',
        title: 'Weekly Report - May 9-15',
        date: '2026-05-15',
        type: 'weekly',
        status: 'completed'
      },
      {
        id: 'rpt2',
        title: 'Monthly Report - May 2026',
        date: '2026-05-15',
        type: 'monthly',
        status: 'completed'
      }
    ]
  }),
  getReport: (id) => Promise.resolve({}),
  downloadReport: (id) => Promise.resolve({ download_url: '#' }),
}

export default api
