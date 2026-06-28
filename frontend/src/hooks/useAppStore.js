import { create } from 'zustand'

export const useAppStore = create((set) => ({
  sessionId: null,
  userId: 'user_1',
  bpmHistory: [],
  currentBPM: null,
  isMonitoring: false,
  
  setSessionId: (sessionId) => set({ sessionId }),
  setCurrentBPM: (bpm) => set({ currentBPM: bpm }),
  addBPMReading: (bpm) => set((state) => ({
    bpmHistory: [...state.bpmHistory, bpm],
  })),
  startMonitoring: () => set({ isMonitoring: true, bpmHistory: [] }),
  stopMonitoring: () => set({ isMonitoring: false }),
  resetSession: () => set({
    sessionId: null,
    bpmHistory: [],
    currentBPM: null,
    isMonitoring: false,
  }),
}))
