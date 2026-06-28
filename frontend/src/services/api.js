import axios from 'axios'

const API_BASE_URL = import.meta.env.VITE_API_URL || '/api'

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 10000,
})

let refreshInFlight = null

// Request interceptor
api.interceptors.request.use(
  (config) => {
    const token = localStorage.getItem('vitalsense_token')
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
  async (error) => {
    const originalRequest = error.config
    const status = error.response?.status

    if (status === 401 && originalRequest && !originalRequest._retry) {
      const refreshToken = localStorage.getItem('vitalsense_refresh')
      if (refreshToken) {
        originalRequest._retry = true
        try {
          refreshInFlight = refreshInFlight || authAPI.refresh(refreshToken)
          const refreshed = await refreshInFlight
          refreshInFlight = null
          if (refreshed?.access_token) {
            localStorage.setItem('vitalsense_token', refreshed.access_token)
            originalRequest.headers = originalRequest.headers || {}
            originalRequest.headers.Authorization = `Bearer ${refreshed.access_token}`
            return api(originalRequest)
          }
        } catch (refreshError) {
          refreshInFlight = null
          localStorage.removeItem('vitalsense_token')
          localStorage.removeItem('vitalsense_refresh')
        }
      }
    }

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
  predictBPM: (payload, config = {}) => api.post('/predict', payload, config),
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
  generateSession: (sessionId) => api.post('/insights/generate', null, { params: { session_id: sessionId } }),
}

// Diagnostics endpoints
export const diagnosticsAPI = {
  getSystemStatus: () => api.get('/system-status'),
  getInferenceDiags: () => api.get('/diagnostics/inference'),
  getDatabaseDiags: () => api.get('/diagnostics/database'),
  getAllDiags: () => api.get('/diagnostics/all'),
}

// Auth endpoints
export const authAPI = {
  login: (email, password, rememberMe = false) =>
    api.post('/auth/login', { email, password, remember_me: rememberMe }),
  signup: (payload) => api.post('/auth/signup', payload),
  refresh: (refreshToken) => api.post('/auth/refresh', { refresh_token: refreshToken }),
  logout: (refreshToken) => api.post('/auth/logout', { refresh_token: refreshToken }),
  me: () => api.get('/auth/me'),
  getHealthProfile: () => api.get('/auth/health-profile'),
  updateHealthProfile: (payload) => api.post('/auth/health-profile', payload),
}

// Chatbot
export const chatbotAPI = {
  ask: (question, sessionId) =>
    api.post('/chatbot/ask', { question, session_id: sessionId || undefined }),
  getHistory: () => api.get('/chatbot/history'),
}

// Reports — real PDF from backend
export const reportsAPI = {
  downloadSessionPdf: async (sessionId) => {
    const token = localStorage.getItem('vitalsense_token')
    const base = import.meta.env.VITE_API_URL || '/api'
    const res = await fetch(`${base}/reports/${sessionId}/pdf`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    })
    if (!res.ok) throw new Error('PDF generation failed')
    return res.blob()
  },
  getReports: (params) => sessionsAPI.getSessions(params),
}

// User profile (uses auth health-profile when available)
export const userAPI = {
  getProfile: () => authAPI.getHealthProfile().catch(() => ({
    id: 'guest',
    name: 'Guest',
    email: '',
  })),
  updateProfile: (payload) => authAPI.updateHealthProfile(payload),
  getSettings: () => Promise.resolve({
    hardwareInput: 'USB Camera',
    calibrationMode: 'Auto',
    notificationsEnabled: true,
    dataCollectionEnabled: true
  }),
  updateSettings: (payload) => Promise.resolve({ success: true }),
}

export default api
