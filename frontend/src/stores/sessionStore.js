import { create } from 'zustand'

export const SESSION_DURATION_SEC = 300

const emptyTimeline = () => ({
  bpm: [],
  respiratory: [],
  hrv: [],
  stress: [],
  perfusion: [],
  confidence: [],
  signalQuality: [],
  fftConfidence: [],
  motion: [],
  timestamps: [],
})

const useSessionStore = create((set, get) => ({
  currentSession: null,
  sessionRemainingSec: SESSION_DURATION_SEC,
  sessionTimeline: emptyTimeline(),
  sessionHistory: [],
  analytics: null,
  aiInsights: null,
  reports: [],
  patientProfile: null,
  affectState: 'Insufficient signal',

  startSession: ({ sessionId, durationLimitSec = SESSION_DURATION_SEC }) =>
    set({
      currentSession: {
        id: sessionId,
        startedAt: Date.now(),
        durationLimitSec,
        status: 'active',
      },
      sessionRemainingSec: durationLimitSec,
      sessionTimeline: emptyTimeline(),
      analytics: null,
      aiInsights: null,
      affectState: 'Insufficient signal',
    }),

  tickCountdown: (elapsedSec) => {
    const limit = get().currentSession?.durationLimitSec || SESSION_DURATION_SEC
    set({ sessionRemainingSec: Math.max(0, limit - elapsedSec) })
  },

  appendFrame: (data, debug = {}) => {
    const tl = { ...get().sessionTimeline }
    const ts = Date.now()
    tl.timestamps = [...tl.timestamps.slice(-299), ts]
    if (data.valid_prediction && data.heart_rate != null) {
      tl.bpm = [...tl.bpm.slice(-299), Math.round(data.heart_rate)]
    }
    if (data.confidence != null) tl.confidence = [...tl.confidence.slice(-299), data.confidence]
    if (data.respiratory_rate != null && data.respiratory_valid) {
      tl.respiratory = [...tl.respiratory.slice(-299), Math.round(data.respiratory_rate)]
    }
    if (data.hrv_ms != null && data.hrv_valid) {
      tl.hrv = [...tl.hrv.slice(-299), Math.round(data.hrv_ms)]
    }
    if (data.stress_score != null) tl.stress = [...tl.stress.slice(-299), data.stress_score]
    if (data.perfusion_score != null) tl.perfusion = [...tl.perfusion.slice(-299), data.perfusion_score]
    if (data.signal_quality != null) tl.signalQuality = [...tl.signalQuality.slice(-299), data.signal_quality]
    if (debug.fft_confidence != null) tl.fftConfidence = [...tl.fftConfidence.slice(-299), debug.fft_confidence]
    if (debug.motion_score != null) tl.motion = [...tl.motion.slice(-299), debug.motion_score]

    const meta = data.session_meta || {}
    if (meta.remaining_seconds != null) {
      set({ sessionRemainingSec: meta.remaining_seconds })
    }

    const affect = data.stress_state || debug.stress_state || debug.affect_state
    set({
      sessionTimeline: tl,
      ...(affect ? { affectState: affect } : {}),
    })
  },

  setAiInsights: (insights) => set({ aiInsights: insights }),

  completeSession: (payload = {}) => {
    const cur = get().currentSession
    if (!cur) return
    const completed = {
      ...cur,
      status: 'completed',
      endedAt: Date.now(),
      metrics: payload.metrics || null,
      aiSummary: payload.ai_summary || null,
    }
    set((state) => ({
      currentSession: completed,
      sessionHistory: [completed, ...state.sessionHistory].slice(0, 50),
      aiInsights: payload.ai_summary || state.aiInsights,
      analytics: payload.metrics
        ? {
            bpmSeries: payload.metrics.bpm_series || [],
            respiratorySeries: payload.metrics.respiratory_series || [],
            hrvSeries: payload.metrics.hrv_series || [],
            sessionQuality: payload.metrics.session_quality,
            fftConsistency: payload.metrics.fft_consistency,
            affect: payload.metrics.affect,
          }
        : state.analytics,
      affectState: payload.metrics?.affect?.affect_state || state.affectState,
    }))
  },

  setSessionHistory: (sessions) => set({ sessionHistory: sessions }),

  setPatientProfile: (profile) => set({ patientProfile: profile }),

  addReport: (report) =>
    set((state) => ({ reports: [report, ...state.reports] })),

  resetLiveSession: () =>
    set({
      currentSession: null,
      sessionRemainingSec: SESSION_DURATION_SEC,
      sessionTimeline: emptyTimeline(),
    }),
}))

export default useSessionStore
