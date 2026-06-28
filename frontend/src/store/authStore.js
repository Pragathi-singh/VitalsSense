import { create } from 'zustand'
import { authAPI } from '../services/api'

const EMPTY_PROFILE = {
  age: null,
  gender: '',
  height: null,
  weight: null,
  blood_group: '',
  allergies: '',
  medical_history: '',
  medications: '',
  smoking_status: '',
  alcohol_consumption: '',
  sleep_quality: '',
  exercise_frequency: '',
  stress_level: '',
  emergency_contact: '',
  cardiac_conditions: '',
  respiratory_conditions: '',
  stress_anxiety_history: '',
  restingBPM: null,
  activityLevel: '',
  onboardingComplete: false,
}

const normalizeProfile = (profile = {}) => ({
  ...EMPTY_PROFILE,
  ...profile,
  height: profile.height ?? profile.height_cm ?? null,
  weight: profile.weight ?? profile.weight_kg ?? null,
  restingBPM: profile.restingBPM ?? profile.resting_bpm ?? null,
  activityLevel: profile.activityLevel ?? profile.activity_level ?? '',
  blood_group: profile.blood_group ?? '',
  allergies: profile.allergies ?? '',
  medical_history: profile.medical_history ?? '',
  medications: profile.medications ?? '',
  smoking_status: profile.smoking_status ?? '',
  alcohol_consumption: profile.alcohol_consumption ?? '',
  sleep_quality: profile.sleep_quality ?? '',
  exercise_frequency: profile.exercise_frequency ?? '',
  stress_level: profile.stress_level ?? '',
  emergency_contact: profile.emergency_contact ?? '',
  cardiac_conditions: profile.cardiac_conditions ?? '',
  respiratory_conditions: profile.respiratory_conditions ?? '',
  stress_anxiety_history: profile.stress_anxiety_history ?? '',
  onboardingComplete:
    profile.onboardingComplete ?? Boolean(profile.age || profile.gender || profile.height || profile.weight),
})

const persistSession = ({ token, refreshToken, user, profile, rememberMe }) => {
  if (token) localStorage.setItem('vitalsense_token', token)
  if (refreshToken) localStorage.setItem('vitalsense_refresh', refreshToken)
  if (user) localStorage.setItem('vitalsense_user', JSON.stringify(user))
  if (profile) localStorage.setItem('vitalsense_health_profile', JSON.stringify(profile))
  localStorage.setItem('vitalsense_remember', rememberMe ? '1' : '0')
}

const clearSession = () => {
  localStorage.removeItem('vitalsense_token')
  localStorage.removeItem('vitalsense_refresh')
  localStorage.removeItem('vitalsense_user')
  localStorage.removeItem('vitalsense_health_profile')
  localStorage.removeItem('vitalsense_remember')
}

export const useAuthStore = create((set, get) => ({
  isAuthenticated: false,
  user: null,
  token: null,
  refreshToken: null,
  loading: false,
  initialized: false,
  error: null,
  healthProfile: EMPTY_PROFILE,

  initialize: async () => {
    if (get().initialized) return
    set({ loading: true })

    const token = localStorage.getItem('vitalsense_token')
    const refreshToken = localStorage.getItem('vitalsense_refresh')
    const storedUser = localStorage.getItem('vitalsense_user')
    const storedProfile = localStorage.getItem('vitalsense_health_profile')

    if (!token && !refreshToken) {
      set({ loading: false, initialized: true })
      return
    }

    try {
      const me = await authAPI.me()
      const user = {
        id: me.user_id,
        user_id: me.user_id,
        email: me.email,
        name: me.name,
      }
      const profile = normalizeProfile(me.profile || (storedProfile ? JSON.parse(storedProfile) : {}))
      persistSession({
        token: token || localStorage.getItem('vitalsense_token'),
        refreshToken,
        user,
        profile,
        rememberMe: localStorage.getItem('vitalsense_remember') === '1',
      })
      set({
        isAuthenticated: true,
        token: token || localStorage.getItem('vitalsense_token'),
        refreshToken,
        user,
        healthProfile: profile,
        loading: false,
        initialized: true,
      })
      return
    } catch (error) {
      if (refreshToken) {
        try {
          const refreshed = await authAPI.refresh(refreshToken)
          const user = {
            id: refreshed.user_id,
            user_id: refreshed.user_id,
            email: refreshed.email,
            name: refreshed.name,
          }
          const profile = normalizeProfile(
            refreshed.profile || (storedProfile ? JSON.parse(storedProfile) : {})
          )
          persistSession({
            token: refreshed.access_token,
            refreshToken,
            user,
            profile,
            rememberMe: true,
          })
          set({
            isAuthenticated: true,
            token: refreshed.access_token,
            refreshToken,
            user,
            healthProfile: profile,
            loading: false,
            initialized: true,
          })
          return
        } catch (refreshError) {
          clearSession()
        }
      }

      if (storedUser) {
        try {
          const user = JSON.parse(storedUser)
          const profile = normalizeProfile(storedProfile ? JSON.parse(storedProfile) : {})
          set({
            isAuthenticated: Boolean(token),
            token,
            refreshToken,
            user,
            healthProfile: profile,
            loading: false,
            initialized: true,
          })
          return
        } catch {
          clearSession()
        }
      }

      set({ loading: false, initialized: true })
    }
  },

  login: async (email, password, rememberMe = false) => {
    set({ loading: true, error: null })
    try {
      const data = await authAPI.login(email, password, rememberMe)
      const user = { id: data.user_id, user_id: data.user_id, email: data.email, name: data.name }
      const profile = normalizeProfile(data.profile || {})
      persistSession({
        token: data.access_token,
        refreshToken: data.refresh_token,
        user,
        profile,
        rememberMe,
      })
      set({
        isAuthenticated: true,
        token: data.access_token,
        refreshToken: data.refresh_token || null,
        user,
        healthProfile: profile,
        loading: false,
      })
      return { success: true }
    } catch (error) {
      const msg = error?.detail || error?.message || 'Login failed'
      set({ error: msg, loading: false })
      return { success: false, error: msg }
    }
  },

  signup: async (payload) => {
    set({ loading: true, error: null })
    try {
      const request = {
        remember_me: Boolean(payload.rememberMe),
        ...payload,
      }
      const data = await authAPI.signup(request)
      const user = { id: data.user_id, user_id: data.user_id, email: data.email, name: data.name }
      const profile = normalizeProfile(data.profile || payload)
      persistSession({
        token: data.access_token,
        refreshToken: data.refresh_token,
        user,
        profile,
        rememberMe: Boolean(payload.rememberMe),
      })
      set({
        isAuthenticated: true,
        token: data.access_token,
        refreshToken: data.refresh_token || null,
        user,
        healthProfile: profile,
        loading: false,
      })
      return { success: true }
    } catch (error) {
      const msg = error?.detail || error?.message || 'Signup failed'
      set({ error: msg, loading: false })
      return { success: false, error: msg }
    }
  },

  updateHealthProfile: async (healthData) => {
    set({ loading: true, error: null })
    try {
      const payload = normalizeProfile(healthData)
      await authAPI.updateHealthProfile(payload)
      const merged = normalizeProfile({ ...get().healthProfile, ...payload, onboardingComplete: true })
      localStorage.setItem('vitalsense_health_profile', JSON.stringify(merged))
      set({ healthProfile: merged, loading: false })
      return { success: true }
    } catch (error) {
      const msg = error?.detail || error?.message || 'Profile update failed'
      set({ error: msg, loading: false })
      return { success: false, error: msg }
    }
  },

  refreshSession: async () => {
    const refreshToken = localStorage.getItem('vitalsense_refresh')
    if (!refreshToken) return false
    try {
      const refreshed = await authAPI.refresh(refreshToken)
      const currentUser = get().user || {
        id: refreshed.user_id,
        user_id: refreshed.user_id,
        email: refreshed.email,
        name: refreshed.name,
      }
      persistSession({
        token: refreshed.access_token,
        refreshToken,
        user: currentUser,
        profile: get().healthProfile,
        rememberMe: localStorage.getItem('vitalsense_remember') === '1',
      })
      set({ token: refreshed.access_token, isAuthenticated: true })
      return true
    } catch {
      clearSession()
      set({ isAuthenticated: false, token: null, refreshToken: null, user: null })
      return false
    }
  },

  logout: async () => {
    const refreshToken = localStorage.getItem('vitalsense_refresh')
    try {
      if (refreshToken) await authAPI.logout(refreshToken)
    } catch {
      // Client-side logout should still complete if revocation fails.
    }
    clearSession()
    set({
      isAuthenticated: false,
      user: null,
      token: null,
      refreshToken: null,
      healthProfile: EMPTY_PROFILE,
    })
  },

  setError: (error) => set({ error }),
  clearError: () => set({ error: null }),
}))

export { EMPTY_PROFILE, normalizeProfile }
