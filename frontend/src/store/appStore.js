import { create } from 'zustand'

// App Store - Global state management
export const useAppStore = create((set) => ({
  // UI State
  sidebarOpen: true,
  darkMode: true,
  notifications: [],

  // User Data
  user: null,
  settings: {
    cameraDevice: 'default',
    updateInterval: 5,
    aiAnalysisLevel: 'advanced',
    theme: 'dark',
  },

  // Monitoring Data
  isMonitoring: false,
  currentSession: null,
  realtimeData: {
    bpm: 0,
    confidence: 0,
    quality: 0,
    timestamp: null,
  },

  // Historical Data
  bpmHistory: [],
  sessions: [],
  reports: [],

  // Actions - UI
  toggleSidebar: () => set((state) => ({ sidebarOpen: !state.sidebarOpen })),
  toggleDarkMode: () => set((state) => ({ darkMode: !state.darkMode })),

  // Actions - Notifications
  addNotification: (message, type = 'info') =>
    set((state) => ({
      notifications: [...state.notifications, { id: Date.now(), message, type }],
    })),
  removeNotification: (id) =>
    set((state) => ({
      notifications: state.notifications.filter((n) => n.id !== id),
    })),

  // Actions - User
  setUser: (user) => set({ user }),
  updateSettings: (settings) =>
    set((state) => ({
      settings: { ...state.settings, ...settings },
    })),

  // Actions - Monitoring
  startMonitoring: (sessionData) =>
    set({
      isMonitoring: true,
      currentSession: sessionData,
    }),
  stopMonitoring: () =>
    set({
      isMonitoring: false,
    }),
  updateRealtimeData: (data) =>
    set((state) => ({
      realtimeData: { ...data, timestamp: new Date() },
      bpmHistory: [...state.bpmHistory.slice(-99), data.bpm],
    })),

  // Actions - Historical Data
  setSessions: (sessions) => set({ sessions }),
  addSession: (session) =>
    set((state) => ({
      sessions: [session, ...state.sessions],
    })),
  setReports: (reports) => set({ reports }),

  // Reset
  reset: () =>
    set({
      user: null,
      isMonitoring: false,
      currentSession: null,
      realtimeData: { bpm: 0, confidence: 0, quality: 0, timestamp: null },
      bpmHistory: [],
      sessions: [],
      reports: [],
    }),
}))

// Analytics Store
export const useAnalyticsStore = create((set) => ({
  // Data
  bpmTrends: [],
  signalQuality: [],
  stressMetrics: [],
  healthScore: 0,

  // Filters
  dateRange: { start: null, end: null },
  timeRange: 'weekly',

  // Actions
  setBPMTrends: (data) => set({ bpmTrends: data }),
  setSignalQuality: (data) => set({ signalQuality: data }),
  setStressMetrics: (data) => set({ stressMetrics: data }),
  setHealthScore: (score) => set({ healthScore: score }),
  setDateRange: (range) => set({ dateRange: range }),
  setTimeRange: (range) => set({ timeRange: range }),
}))

// UI Theme Store
export const useThemeStore = create((set) => ({
  theme: 'dark',
  colors: {
    primary: '#00f0ff',
    secondary: '#0080ff',
    accent: '#9d4edd',
    background: '#0f172a',
    surface: '#1a1f35',
  },

  setTheme: (theme) => set({ theme }),
}))
