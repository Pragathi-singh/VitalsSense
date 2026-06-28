import { useState, useEffect, useRef, useCallback } from 'react'
import { predictionAPI, insightsAPI } from '../services/api'
import useMonitorStore from '../stores/monitorStore'
import useSessionStore, { SESSION_DURATION_SEC } from '../stores/sessionStore'

const CAPTURE_MS_MIN = 100
const CAPTURE_MS_MAX = 170
const CAPTURE_MS_BUSY = 50
const CAPTURE_MS_OVERLOAD = 200
const MAX_WAVEFORM_POINTS = 40
const JPEG_QUALITY = 0.48
const CAPTURE_WIDTH = 256
const CAPTURE_HEIGHT = 192
const STORE_UPDATE_INTERVAL_MS = 350

const createHiddenCaptureCanvas = () => {
  const canvas = document.createElement('canvas')
  canvas.style.position = 'fixed'
  canvas.style.left = '-9999px'
  canvas.style.top = '-9999px'
  canvas.width = CAPTURE_WIDTH
  canvas.height = CAPTURE_HEIGHT
  document.body.appendChild(canvas)
  return canvas
}

const captureFrameBlob = (video, canvas) =>
  new Promise((resolve) => {
    if (!video || !canvas) {
      resolve(null)
      return
    }
    const context = canvas.getContext('2d')
    canvas.width = CAPTURE_WIDTH
    canvas.height = CAPTURE_HEIGHT
    context.drawImage(video, 0, 0, CAPTURE_WIDTH, CAPTURE_HEIGHT)
    canvas.toBlob((blob) => resolve(blob), 'image/jpeg', JPEG_QUALITY)
  })

const getAdaptiveCaptureInterval = (latencyMs, pending) => {
  if (pending) return CAPTURE_MS_BUSY
  if (latencyMs > 280) return CAPTURE_MS_OVERLOAD
  if (latencyMs > 160) return CAPTURE_MS_MAX
  if (latencyMs < 90) return CAPTURE_MS_MIN
  return 130
}

const useMonitoring = () => {
  const [isMonitoring, setIsMonitoring] = useState(false)
  const [currentBPM, setCurrentBPM] = useState(0)
  const [displayBPM, setDisplayBPM] = useState(0)
  const [confidenceScore, setConfidenceScore] = useState(0)
  const [signalQuality, setSignalQuality] = useState(0)
  const [sessionId, setSessionId] = useState(null)
  const [waveformData, setWaveformData] = useState([])
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)
  const [sessionDuration, setSessionDuration] = useState(0)

  const videoRef = useRef(null)
  const streamRef = useRef(null)
  const captureCanvasRef = useRef(null)
  const captureTimerRef = useRef(null)
  const durationIntervalRef = useRef(null)
  const insightIntervalRef = useRef(null)
  const bpmHistoryRef = useRef([])
  const frameIndexRef = useRef(0)
  const sessionIdRef = useRef(null)
  const lastCaptureTimestampRef = useRef(null)
  const lastFrameTimestampRef = useRef(null)
  const pendingRequestRef = useRef(false)
  const captureActiveRef = useRef(false)
  const framesSentRef = useRef(0)
  const framesReceivedRef = useRef(0)
  const droppedFramesRef = useRef(0)
  const captureStatsRef = useRef({
    droppedFrames: 0,
    captureFps: 0,
    processingFps: 0,
    backendQueue: 0,
  })
  const captureTimestampsRef = useRef([])
  const lastLatencyMsRef = useRef(120)
  const lastStoreUpdateRef = useRef(0)
  const processingTimestampsRef = useRef([])
  const captureFnRef = useRef(null)
  const stopMonitoringRef = useRef(null)

  const stopVideoStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop())
      streamRef.current = null
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null
    }
    if (captureCanvasRef.current && captureCanvasRef.current.parentNode) {
      captureCanvasRef.current.parentNode.removeChild(captureCanvasRef.current)
      captureCanvasRef.current = null
    }
  }, [])

  const recordCaptureFps = useCallback(() => {
    const now = Date.now()
    captureTimestampsRef.current.push(now)
    if (captureTimestampsRef.current.length > 30) {
      captureTimestampsRef.current.shift()
    }
    const stamps = captureTimestampsRef.current
    if (stamps.length < 2) return 0
    const span = stamps[stamps.length - 1] - stamps[0]
    if (span <= 0) return 0
    return Math.round(((stamps.length - 1) / span) * 1000)
  }, [])

  const recordProcessingFps = useCallback(() => {
    const now = Date.now()
    processingTimestampsRef.current.push(now)
    if (processingTimestampsRef.current.length > 30) {
      processingTimestampsRef.current.shift()
    }
    const stamps = processingTimestampsRef.current
    if (stamps.length < 2) return 0
    const span = stamps[stamps.length - 1] - stamps[0]
    if (span <= 0) return 0
    return Math.round(((stamps.length - 1) / span) * 1000)
  }, [])

  const scheduleNextCapture = useCallback((delayMs) => {
    if (captureTimerRef.current) {
      clearTimeout(captureTimerRef.current)
    }
    if (!captureActiveRef.current) return
    const interval =
      delayMs ?? getAdaptiveCaptureInterval(lastLatencyMsRef.current, pendingRequestRef.current)
    captureTimerRef.current = window.setTimeout(() => captureFnRef.current?.(), interval)
  }, [])

  const captureAndPredict = useCallback(async () => {
    if (!captureActiveRef.current || !videoRef.current || videoRef.current.readyState < 2) {
      if (captureActiveRef.current) {
        scheduleNextCapture(CAPTURE_MS_MAX)
      }
      return
    }
    if (pendingRequestRef.current) {
      droppedFramesRef.current += 1
      captureStatsRef.current = {
        ...captureStatsRef.current,
        droppedFrames: droppedFramesRef.current,
        backendQueue: 1,
      }
      console.warn('FPS_DEBUG drop: backend busy', {
        dropped_frames: droppedFramesRef.current,
        backend_queue: 1,
      })
      scheduleNextCapture(CAPTURE_MS_BUSY)
      return
    }

    pendingRequestRef.current = true
    const captureFps = recordCaptureFps()
    try {
      const timestamp = Date.now()
      const captureCanvas = captureCanvasRef.current || createHiddenCaptureCanvas()
      captureCanvasRef.current = captureCanvas

      const blob = await captureFrameBlob(videoRef.current, captureCanvas)
      if (!blob) {
        throw new Error('Unable to capture camera frame')
      }

      const now = Date.now()
      let captureIntervalMs = CAPTURE_MS_MIN
      if (lastCaptureTimestampRef.current !== null) {
        captureIntervalMs = Math.max(1, now - lastCaptureTimestampRef.current)
      }
      lastCaptureTimestampRef.current = now
      framesSentRef.current += 1
      lastFrameTimestampRef.current = new Date(now).toISOString()

      const formData = new FormData()
      formData.append('file', blob, 'frame.jpg')

      const params = {
        frame_index: frameIndexRef.current,
        capture_ts_ms: now,
      }
      if (sessionIdRef.current) {
        params.session_id = sessionIdRef.current
      }

      const startMs = performance.now()
      const data = await predictionAPI.predictBPM(formData, { params })
      const latencyMs = Math.round(performance.now() - startMs)
      lastLatencyMsRef.current = latencyMs
      recordProcessingFps()
      const payloadSize = blob.size
      const processingFps = recordProcessingFps()
      const dropped = droppedFramesRef.current

      captureStatsRef.current = {
        droppedFrames: dropped,
        captureFps,
        processingFps,
        backendQueue: pendingRequestRef.current ? 1 : 0,
      }
      console.log('FPS_DEBUG', {
        capture_fps: captureFps,
        processing_fps: processingFps,
        dropped_frames: dropped,
        backend_queue: captureStatsRef.current.backendQueue,
        latency_ms: latencyMs,
      })

      framesReceivedRef.current += 1
      const debugPayload = data.debug || {}
      const bufferFillPercent = Number.isFinite(data.buffer_fill) ? Math.round((data.buffer_fill || 0) * 100) : 0
      const bpmValue = data.heart_rate !== null && data.heart_rate !== undefined ? Math.round(data.heart_rate) : 0
      const bpmValidFlag = Boolean(data.valid_prediction && data.heart_rate != null)
      const hasRespRate = data.respiratory_rate != null && data.respiratory_rate !== undefined
      const respValid =
        Boolean(data.respiratory_valid ?? debugPayload.respiratory_valid) ||
        (bpmValidFlag && hasRespRate)
      const resp = respValid && hasRespRate ? Math.round(data.respiratory_rate) : null
      const hasHrv = data.hrv_ms != null && data.hrv_ms !== undefined
      const hrvValid =
        Boolean(data.hrv_valid ?? debugPayload.hrv_valid) || (bpmValidFlag && hasHrv)
      const hrv = hrvValid && hasHrv ? Math.round(data.hrv_ms) : null
      const confidencePct =
        data.confidence_percent ??
        debugPayload.confidence_percent ??
        Math.round(
          Math.max(
            0,
            Math.min(100, (Number(data.confidence) || Number(debugPayload.prediction_confidence) || 0) * 100)
          )
        )
      const qualityPct =
        data.signal_quality_percent ??
        debugPayload.signal_quality_percent ??
        Math.round((Number(data.signal_quality) || 0) * 100)
      const faceDetectedFlag = Boolean(data.face_detected ?? debugPayload.face_detected)
      const roiValidFlag = Boolean(data.roi_valid ?? debugPayload.roi_valid)
      const isSignalValid = Boolean(debugPayload.signal_valid || (debugPayload.signal_variance || 0) > 1e-6)
      const isFftActive = Boolean(
        debugPayload.fft_active ||
          (Array.isArray(debugPayload.fft_freqs) && debugPayload.fft_freqs.length > 0)
      )
      const signalSeries =
        (Array.isArray(debugPayload.normalized_signal) && debugPayload.normalized_signal.length > 0
          ? debugPayload.normalized_signal
          : null) ||
        (Array.isArray(debugPayload.filtered_signal) && debugPayload.filtered_signal.length > 0
          ? debugPayload.filtered_signal
          : null)
      const filteredWaveform = signalSeries
        ? signalSeries.map((value, index) => ({ time: index + 1, signal: Number(value) }))
        : null
      if (bpmValidFlag) {
        bpmHistoryRef.current.push(bpmValue)
      }
      frameIndexRef.current += 1
      useSessionStore.getState().appendFrame(data, debugPayload)

      const history = bpmHistoryRef.current.slice(-MAX_WAVEFORM_POINTS)
      const bpmWaveform = history.map((value, index) => ({ time: index + 1, signal: value }))
      const waveform = filteredWaveform || bpmWaveform
      const shouldUpdateStore = timestamp - (lastStoreUpdateRef.current || 0) >= STORE_UPDATE_INTERVAL_MS
      if (shouldUpdateStore) {
        lastStoreUpdateRef.current = timestamp
        setWaveformData(waveform)
        setCurrentBPM(bpmValidFlag ? bpmValue : 0)
        if (bpmValidFlag) setDisplayBPM(bpmValue)
        setConfidenceScore(confidencePct)
        setSignalQuality(qualityPct)
      }

      if (!shouldUpdateStore) {
        useMonitorStore.getState().setState({
          framesSent: framesSentRef.current,
          framesReceived: framesReceivedRef.current,
          backendLatencyMs: latencyMs,
          captureFps: captureFps,
          processingFps: processingFps,
          droppedFrames: dropped,
          backendQueue: 0,
          bufferFill: debugPayload.buffer_fill ?? data.buffer_fill ?? 0,
          bufferSize: debugPayload.buffer_size || 0,
          bpmValid: bpmValidFlag,
          faceDetected: faceDetectedFlag,
          roiValid: roiValidFlag,
        })
        setError(null)
        return
      }

      useMonitorStore.getState().setState({
        sessionId: sessionIdRef.current,
        isMonitoring: true,
        cameraActive: true,
        framesSent: framesSentRef.current,
        framesReceived: framesReceivedRef.current,
        lastFrameTimestamp: lastFrameTimestampRef.current,
        heartRate: bpmValidFlag ? bpmValue : 0,
        mlBpm: debugPayload.ml_bpm || null,
        bpmSource: debugPayload.bpm_source || null,
        respiratoryRate: resp ?? 0,
        respiratoryValid: respValid,
        respiratoryConfidence: Number(data.respiratory_confidence || debugPayload.respiratory_confidence || 0),
        respiratoryTrend: data.respiratory_trend || debugPayload.respiratory_trend || 'insufficient',
        hrvMs: hrv ?? 0,
        hrvValid: hrvValid,
        sdnnMs: debugPayload.sdnn_ms ?? data.sdnn_ms,
        rmssdMs: debugPayload.rmssd_ms ?? data.rmssd_ms,
        hrvTrend: data.hrv_trend || debugPayload.hrv_trend || 'insufficient',
        stressScore:
          data.stress_valid || (bpmValidFlag && data.stress_score != null)
            ? Number((data.stress_score || 0).toFixed(2))
            : null,
        stressState:
          bpmValidFlag && (data.stress_state || debugPayload.stress_state)
            ? data.stress_state || debugPayload.stress_state
            : 'Insufficient signal',
        stressValid:
          Boolean(data.stress_valid ?? debugPayload.stress_valid) ||
          (bpmValidFlag && (data.stress_state || debugPayload.stress_state) !== 'Insufficient signal'),
        stressTrend: data.stress_trend || debugPayload.stress_trend || 'insufficient',
        perfusionScore:
          data.perfusion_valid || (bpmValidFlag && data.perfusion_percent > 0)
            ? data.perfusion_score ?? (data.perfusion_percent || 0) / 100
            : null,
        perfusionValid:
          Boolean(data.perfusion_valid ?? debugPayload.perfusion_valid) ||
          (bpmValidFlag && (data.perfusion_percent || debugPayload.perfusion_percent) > 0),
        perfusionPercent: data.perfusion_percent ?? debugPayload.perfusion_percent ?? 0,
        perfusionTrend: data.perfusion_trend || debugPayload.perfusion_trend || 'insufficient',
        signalQuality: qualityPct,
        healthScore: Number(data.health_score || 0),
        confidence: confidencePct / 100,
        confidencePercent: confidencePct,
        aiInsight: data.ai_insight || null,
        waveform: waveform,
        sessionDuration: sessionDuration,
        debug: debugPayload,
        rejectionReason: debugPayload.rejection_reason || null,
        bufferFill: debugPayload.buffer_fill ?? data.buffer_fill ?? 0,
        bufferSize: debugPayload.buffer_size || 0,
        requiredBufferSize: debugPayload.required_buffer_size || 60,
        faceStability: debugPayload.face_stability || 0,
        illuminationStability: debugPayload.illumination_stability || 0,
        roiCoverage: debugPayload.roi_coverage || 0,
        fftPeakBpm: debugPayload.fft_peak_bpm || 0,
        fftConfidence: debugPayload.fft_confidence || 0,
        roiValid: roiValidFlag,
        faceDetected: faceDetectedFlag,
        signalValid: isSignalValid,
        fftActive: isFftActive,
        bpmValid: bpmValidFlag,
        captureIntervalMs: captureIntervalMs,
        backendLatencyMs: latencyMs,
        payloadSizeBytes: payloadSize,
        lastBackendError: null,
        backendStatus: 'ok',
        frameFPS: captureFps,
        captureFps: captureFps,
        processingFps: processingFps,
        droppedFrames: dropped,
        backendQueue: 0,
        uxStatus: debugPayload.ux_status || {},
      })
      setError(null)
    } catch (err) {
      console.error('CAPTURE_PREDICT_ERROR', err)
      setError(err.message || 'Live capture error')
    } finally {
      pendingRequestRef.current = false
      scheduleNextCapture()
    }
  }, [recordCaptureFps, recordProcessingFps, scheduleNextCapture, sessionDuration])

  useEffect(() => {
    captureFnRef.current = captureAndPredict
  }, [captureAndPredict])

  const startMonitoring = useCallback(async () => {
    setLoading(true)
    setError(null)

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }

      const user = JSON.parse(localStorage.getItem('vitalsense_user') || '{}')
      const userId = user?.id || `guest_${Date.now()}`
      const response = await predictionAPI.startSession(userId)
      const limitSec = response.duration_limit_sec || response.duration_seconds || SESSION_DURATION_SEC

      useSessionStore.getState().startSession({
        sessionId: response.session_id,
        durationLimitSec: limitSec,
      })

      setSessionId(response.session_id)
      sessionIdRef.current = response.session_id
      framesSentRef.current = 0
      framesReceivedRef.current = 0
      droppedFramesRef.current = 0
      captureStatsRef.current = {
        droppedFrames: 0,
        captureFps: 0,
        processingFps: 0,
        backendQueue: 0,
      }
      captureTimestampsRef.current = []
      processingTimestampsRef.current = []
      lastFrameTimestampRef.current = null
      pendingRequestRef.current = false
      useMonitorStore.getState().setState({
        sessionId: response.session_id,
        isMonitoring: true,
        cameraActive: true,
        framesSent: 0,
        framesReceived: 0,
        droppedFrames: 0,
        lastFrameTimestamp: null,
      })
      captureActiveRef.current = true
      setIsMonitoring(true)
      bpmHistoryRef.current = []
      frameIndexRef.current = 0
      setSessionDuration(0)
      setCurrentBPM(0)
      setDisplayBPM(0)
      setConfidenceScore(0)
      setSignalQuality(0)
      setWaveformData([])

      captureAndPredict()

      const INSIGHT_INTERVAL_MS = 30000
      try {
        if (sessionIdRef.current) {
          insightIntervalRef.current = window.setInterval(async () => {
            try {
              const resp = await insightsAPI.generateSession(sessionIdRef.current)
              const analysis = resp.analysis || resp
              const summary = analysis.gemini_summary || analysis.insights || analysis
              useMonitorStore.getState().setState({ aiInsight: summary })
              useSessionStore.getState().setAiInsights(analysis)
            } catch (e) {
              console.warn('Periodic insight generation failed', e)
            }
          }, INSIGHT_INTERVAL_MS)
        }
      } catch (e) {
        console.warn('Could not start periodic insights', e)
      }
      durationIntervalRef.current = window.setInterval(() => {
        setSessionDuration((prev) => {
          const next = prev + 1
          useSessionStore.getState().tickCountdown(next)
          if (next >= SESSION_DURATION_SEC && stopMonitoringRef.current) {
            window.setTimeout(() => stopMonitoringRef.current(), 100)
          }
          return next
        })
      }, 1000)
    } catch (err) {
      const message =
        err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError' ||
        err.message?.toLowerCase().includes('permission denied')
          ? 'Camera access denied. Please allow camera permissions in your browser settings and refresh the page.'
          : err.message || 'Failed to start live monitoring'

      setError(message)
      sessionIdRef.current = null
      stopVideoStream()
    } finally {
      setLoading(false)
    }
  }, [captureAndPredict, stopVideoStream])

  const stopMonitoring = useCallback(async () => {
    captureActiveRef.current = false
    if (captureTimerRef.current) {
      clearTimeout(captureTimerRef.current)
      captureTimerRef.current = null
    }
    if (durationIntervalRef.current) {
      clearInterval(durationIntervalRef.current)
      durationIntervalRef.current = null
    }
    if (insightIntervalRef.current) {
      clearInterval(insightIntervalRef.current)
      insightIntervalRef.current = null
    }

    const sid = sessionIdRef.current
    if (sid) {
      try {
        const endResp = await predictionAPI.endSession(sid)
        useSessionStore.getState().completeSession(endResp)
      } catch (e) {
        console.warn('Failed to end session', e)
      }
    }

    sessionIdRef.current = null
    useSessionStore.getState().resetLiveSession()
    setSessionId(null)
    setIsMonitoring(false)
    stopVideoStream()
    useMonitorStore.getState().reset()
  }, [stopVideoStream])

  stopMonitoringRef.current = stopMonitoring

  useEffect(() => {
    return () => {
      captureActiveRef.current = false
      if (captureTimerRef.current) clearTimeout(captureTimerRef.current)
      if (durationIntervalRef.current) clearInterval(durationIntervalRef.current)
      if (insightIntervalRef.current) clearInterval(insightIntervalRef.current)
      stopVideoStream()
    }
  }, [stopVideoStream])

  return {
    videoRef,
    isMonitoring,
    currentBPM,
    displayBPM,
    confidenceScore,
    signalQuality,
    sessionId,
    waveformData,
    error,
    loading,
    sessionDuration,
    sessionLimitSec: SESSION_DURATION_SEC,
    startMonitoring,
    stopMonitoring,
  }
}

export default useMonitoring
