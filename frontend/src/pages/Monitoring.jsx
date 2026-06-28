import { useState } from 'react'
import { motion } from 'framer-motion'
import { LineChart, Line, ResponsiveContainer, XAxis, YAxis, CartesianGrid, Tooltip } from 'recharts'
import MainLayout from '../layouts/MainLayout'
import { ChartCard, MetricCard, AlertCard } from '../components/UIComponents'
import { Video, Heart, AlertTriangle, ShieldCheck, Activity, Zap, Wind, Waves, Brain, Droplets } from 'lucide-react'
import useMonitoring from '../hooks/useMonitoring'
import useMonitorStore from '../stores/monitorStore'
import useSessionStore from '../stores/sessionStore'
import SessionPhaseBar, { resolveSessionPhase } from '../components/SessionPhaseBar'
import AdvancedDiagnostics from '../components/AdvancedDiagnostics'

const Monitoring = () => {
  const {
    videoRef,
    isMonitoring,
    error,
    loading,
    startMonitoring,
    stopMonitoring,
    displayBPM,
    confidenceScore,
    signalQuality: hookSignalQuality,
  } = useMonitoring()

  const sessionDuration = useMonitorStore((s) => s.sessionDuration)
  const bufferFill = useMonitorStore((s) => s.bufferFill)
  const sessionRemainingSec = useSessionStore((s) => s.sessionRemainingSec)
  const sessionPhase = resolveSessionPhase({
    isMonitoring,
    sessionDuration,
    bufferFill: bufferFill ?? 0,
    sessionRemainingSec,
  })

  const {
    sessionId,
    heartRate: currentBPM,
    confidencePercent,
    signalQuality: storeSignalQuality,
    waveform: waveformData,
    debug,
    rejectionReason,
    bufferSize: bufferSizeState,
    requiredBufferSize: requiredBufferSizeState,
    faceStability,
    illuminationStability,
    roiCoverage,
    fftPeakBpm,
    fftConfidence,
    roiValid,
    faceDetected,
    signalValid,
    fftActive,
    bpmValidState,
    cameraActive,
    framesSent,
    framesReceived,
    lastFrameTimestamp,
    captureIntervalMs,
    backendLatencyMs,
    payloadSizeBytes,
    backendStatus,
    lastBackendError,
    frameFPS,
    captureFps,
    processingFps,
    droppedFrames,
    uxStatus,
    respiratoryRate,
    respiratoryValid,
    respiratoryTrend,
    hrvMs,
    hrvValid,
    hrvTrend,
    sdnnMs,
    rmssdMs,
    stressState,
    stressValid,
    stressTrend,
    perfusionPercent,
    perfusionValid,
    perfusionTrend,
  } = useMonitorStore((s) => ({
    sessionId: s.sessionId,
    heartRate: s.heartRate,
    confidence: s.confidence,
    signalQuality: s.signalQuality,
    waveform: s.waveform,
    sessionDuration: s.sessionDuration,
    debug: s.debug,
    rejectionReason: s.rejectionReason,
    bufferFill: s.bufferFill,
    bufferSize: s.bufferSize,
    requiredBufferSize: s.requiredBufferSize,
    faceStability: s.faceStability,
    illuminationStability: s.illuminationStability,
    roiCoverage: s.roiCoverage,
    fftPeakBpm: s.fftPeakBpm,
    fftConfidence: s.fftConfidence,
    roiValid: s.roiValid,
    faceDetected: s.faceDetected,
    signalValid: s.signalValid,
    fftActive: s.fftActive,
    bpmValidState: s.bpmValid,
    cameraActive: s.cameraActive,
    framesSent: s.framesSent,
    framesReceived: s.framesReceived,
    lastFrameTimestamp: s.lastFrameTimestamp,
    captureIntervalMs: s.captureIntervalMs,
    backendLatencyMs: s.backendLatencyMs,
    payloadSizeBytes: s.payloadSizeBytes,
    backendStatus: s.backendStatus,
    lastBackendError: s.lastBackendError,
    frameFPS: s.frameFPS,
    captureFps: s.captureFps,
    processingFps: s.processingFps,
    droppedFrames: s.droppedFrames,
    uxStatus: s.uxStatus || {},
    respiratoryRate: s.respiratoryRate,
    respiratoryValid: s.respiratoryValid,
    respiratoryTrend: s.respiratoryTrend,
    hrvMs: s.hrvMs,
    hrvValid: s.hrvValid,
    hrvTrend: s.hrvTrend,
    sdnnMs: s.sdnnMs,
    rmssdMs: s.rmssdMs,
    stressState: s.stressState,
    stressValid: s.stressValid,
    stressTrend: s.stressTrend,
    perfusionPercent: s.perfusionPercent,
    perfusionValid: s.perfusionValid,
    perfusionTrend: s.perfusionTrend,
  }))

  const trendClass = (trend) => {
    if (trend === 'stable' || trend === 'improving') return 'text-emerald-400'
    if (trend === 'insufficient') return 'text-slate-500'
    return 'text-amber-400'
  }

  const bpmValid = Boolean(bpmValidState)
  const shownBPM = bpmValid ? (displayBPM || currentBPM) : 0
  const confidencePct = confidenceScore || confidencePercent || 0
  const signalQualityPct = hookSignalQuality || storeSignalQuality || 0
  const qualityColor =
    signalQualityPct >= 70 ? 'text-emerald-400' : signalQualityPct >= 45 ? 'text-amber-400' : 'text-red-400'
  const qualityBarColor =
    signalQualityPct >= 70
      ? 'from-emerald-500 to-cyan-500'
      : signalQualityPct >= 45
      ? 'from-amber-500 to-orange-500'
      : 'from-red-500 to-rose-500'
  const bufferSize = Number.isFinite(bufferSizeState)
    ? bufferSizeState
    : Array.isArray(waveformData)
    ? waveformData.length
    : 0
  const requiredBufferSize = Number.isFinite(requiredBufferSizeState)
    ? requiredBufferSizeState
    : 100
  const safeCaptureIntervalMs = typeof captureIntervalMs === 'number' && captureIntervalMs > 0 ? captureIntervalMs : 1000
  const [showStarting, setShowStarting] = useState(false)

  const handleToggleMonitoring = async () => {
    if (isMonitoring) {
      await stopMonitoring()
      setShowStarting(false)
    } else {
      setShowStarting(true)
      await startMonitoring()
      setShowStarting(false)
    }
  }

  const formatDuration = (seconds) => {
    const mins = Math.floor(seconds / 60)
    const secs = seconds % 60
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`
  }

  const analysisLabel = () => {
    if (!bpmValid) return 'Collecting signal...'
    if (currentBPM < 50) return 'Possible Bradycardia'
    if (currentBPM <= 90) return 'Normal resting range'
    if (currentBPM <= 110) return 'Mild elevation'
    return 'Elevated response - review conditions'
  }

  const getOverlayStyle = (box) => {
    if (!box || !videoRef.current) return {}
    const sourceWidth = debug?.frame_width || videoRef.current.videoWidth || 640
    const sourceHeight = debug?.frame_height || videoRef.current.videoHeight || 480
    const [x, y, w, h] = box
    return {
      left: `${(x / sourceWidth) * 100}%`,
      top: `${(y / sourceHeight) * 100}%`,
      width: `${(w / sourceWidth) * 100}%`,
      height: `${(h / sourceHeight) * 100}%`,
    }
  }

  return (
    <MainLayout>
      <div className="container-max py-8 pb-12">
        <motion.div
          initial={{ opacity: 0, y: -20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
          className="mb-8"
        >
          <h1 className="text-4xl font-display font-bold mb-2">Live Monitoring</h1>
          <p className="text-slate-400">Real-time camera-based pulse monitoring with AI inference</p>
          {sessionId && (
            <div className="flex flex-wrap items-center gap-4 mt-2 text-sm">
              <p className="text-slate-600">Session ID: {sessionId.substring(0, 8)}…</p>
              {isMonitoring && (
                <p className="text-cyan-400 font-mono">
                  5-min session: {Math.floor(sessionRemainingSec / 60)}:
                  {String(sessionRemainingSec % 60).padStart(2, '0')} remaining
                </p>
              )}
            </div>
          )}
        </motion.div>

        {error && (
          <motion.div
            initial={{ opacity: 0, y: -10 }}
            animate={{ opacity: 1, y: 0 }}
            className="mb-6 p-4 bg-red-500/20 border border-red-500/50 rounded-lg text-red-300 flex items-center gap-2"
          >
            <AlertTriangle size={20} />
            <span>{error}</span>
          </motion.div>
        )}

        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.2 }}
          className="flex gap-3 mb-8 flex-wrap"
        >
          <motion.button
            whileHover={{ scale: 1.02 }}
            whileTap={{ scale: 0.98 }}
            onClick={handleToggleMonitoring}
            disabled={loading || showStarting}
            className={`px-6 py-3 rounded-lg font-semibold transition-all ${
              isMonitoring
                ? 'bg-gradient-to-r from-red-500 to-red-600 text-white'
                : 'bg-slate-800 text-slate-200 hover:bg-slate-700'
            } ${(loading || showStarting) ? 'opacity-60 cursor-not-allowed' : ''}`}
          >
            {loading || showStarting ? (
              <span className="flex items-center gap-2">
                <motion.div
                  animate={{ rotate: 360 }}
                  transition={{ duration: 1, repeat: Infinity }}
                  className="w-4 h-4 border-2 border-current border-t-transparent rounded-full"
                />
                {isMonitoring ? 'Stopping...' : 'Starting...'}
              </span>
            ) : isMonitoring ? (
              'Stop Monitoring'
            ) : (
              'Start Monitoring'
            )}
          </motion.button>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.3 }}
          className="grid grid-cols-1 lg:grid-cols-3 gap-6 mb-8"
        >
          <motion.div
            whileHover={{ scale: 1.01 }}
            className="card lg:col-span-2 aspect-video bg-slate-900 border border-slate-700 rounded-3xl overflow-hidden relative"
          >
            <video
              ref={videoRef}
              className="w-full h-full object-cover bg-slate-950"
              autoPlay
              muted
              playsInline
            />
            <div className="absolute bottom-4 left-4 bg-slate-950/70 backdrop-blur-md rounded-2xl px-4 py-2 border border-slate-700">
              <p className="text-slate-200 text-sm font-semibold">Camera Feed</p>
              <p className="text-slate-400 text-xs">{isMonitoring ? 'Capturing live frames' : 'Ready for monitoring'}</p>
            </div>
            {debug && debug.face_box && (
              <div className="absolute inset-0 pointer-events-none">
                <div
                  className="absolute border border-cyan-400/70 text-cyan-200 text-[10px] font-semibold px-1.5 py-0.5 rounded bg-slate-950/70"
                  style={{ ...getOverlayStyle(debug.face_box), zIndex: 10 }}
                >
                  Face
                </div>
                {debug.forehead_box && (
                  <div
                    className="absolute border border-emerald-400/80 text-emerald-200 text-[10px] font-semibold px-1.5 py-0.5 rounded bg-slate-950/70"
                    style={{ ...getOverlayStyle(debug.forehead_box), zIndex: 9 }}
                  >
                    Forehead
                  </div>
                )}
                {debug.left_cheek_box && (
                  <div
                    className="absolute border border-violet-400/80 text-violet-200 text-[10px] font-semibold px-1.5 py-0.5 rounded bg-slate-950/70"
                    style={{ ...getOverlayStyle(debug.left_cheek_box), zIndex: 9 }}
                  >
                    Left Cheek
                  </div>
                )}
                {debug.right_cheek_box && (
                  <div
                    className="absolute border border-amber-400/80 text-amber-200 text-[10px] font-semibold px-1.5 py-0.5 rounded bg-slate-950/70"
                    style={{ ...getOverlayStyle(debug.right_cheek_box), zIndex: 9 }}
                  >
                    Right Cheek
                  </div>
                )}
              </div>
            )}
          </motion.div>

          <div className="space-y-6">
            <MetricCard
              title="Current BPM"
              value={
                bpmValid ? (
                  <motion.span
                    key={shownBPM}
                    initial={{ opacity: 0.6, y: 4 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.35, ease: 'easeOut' }}
                  >
                    {shownBPM}
                  </motion.span>
                ) : (
                  'Collecting signal...'
                )
              }
              unit={bpmValid ? 'bpm' : ''}
              description="Live heart rate estimate"
              icon={Heart}
              color="cyan"
            />
            <MetricCard
              title="Confidence"
              value={confidencePct ? `${Math.round(confidencePct)}%` : '--'}
              description="AI confidence in current reading"
              icon={ShieldCheck}
              color="blue"
            />
            <MetricCard
              title="Signal Quality"
              value={<span className={qualityColor}>{`${Math.round(signalQualityPct)}%`}</span>}
              description="Camera signal reliability"
              icon={Activity}
              color="purple"
            >
              <div className="mt-4">
                <div className="h-2 w-full bg-slate-700 rounded-full overflow-hidden">
                  <div
                    className={`h-full bg-gradient-to-r ${qualityBarColor}`}
                    style={{ width: `${Math.min(100, Math.round(signalQualityPct))}%` }}
                  />
                </div>
              </div>
            </MetricCard>
            {confidencePct > 0 && confidencePct < 55 && (
              <AlertCard
                type="warning"
                title="Hold still for better accuracy"
                message="Reduce movement and keep your face centered in even lighting."
              />
            )}
            <div className="flex flex-wrap gap-2">
              {uxStatus?.signal_stable && (
                <span className="px-3 py-1 rounded-full text-xs font-semibold bg-emerald-500/20 text-emerald-300 border border-emerald-500/40">
                  Signal Stable
                </span>
              )}
              {uxStatus?.low_motion && (
                <span className="px-3 py-1 rounded-full text-xs font-semibold bg-cyan-500/20 text-cyan-300 border border-cyan-500/40">
                  Low Motion
                </span>
              )}
              {uxStatus?.good_lighting && (
                <span className="px-3 py-1 rounded-full text-xs font-semibold bg-blue-500/20 text-blue-300 border border-blue-500/40">
                  Good Lighting
                </span>
              )}
            </div>
          </div>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.32 }}
          className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4 mb-8"
        >
          <MetricCard
            title="Respiratory Rate"
            value={respiratoryValid && respiratoryRate ? respiratoryRate : 'Insufficient signal'}
            unit={respiratoryValid && respiratoryRate ? '/min' : ''}
            description={
              <span className={trendClass(respiratoryTrend)}>
                {respiratoryValid ? `Trend: ${respiratoryTrend}` : 'Awaiting stable pulse signal'}
              </span>
            }
            icon={Wind}
            color="blue"
          />
          <MetricCard
            title="HRV (SDNN)"
            value={hrvValid && hrvMs ? Math.round(hrvMs) : 'Insufficient signal'}
            unit={hrvValid && hrvMs ? 'ms' : ''}
            description={
              <span className={trendClass(hrvTrend)}>
                {hrvValid && sdnnMs != null
                  ? `RMSSD ${Math.round(rmssdMs || 0)} ms · ${hrvTrend}`
                  : 'Need more stable BPM history'}
              </span>
            }
            icon={Waves}
            color="purple"
          />
          <MetricCard
            title="Stress State"
            value={stressValid ? stressState : 'Insufficient signal'}
            description={
              <span className={trendClass(stressTrend)}>
                {stressValid ? `Trend: ${stressTrend}` : 'Hold still for assessment'}
              </span>
            }
            icon={Brain}
            color="cyan"
          />
          <MetricCard
            title="Perfusion Quality"
            value={perfusionValid ? `${perfusionPercent}%` : 'Insufficient signal'}
            description={
              <span className={trendClass(perfusionTrend)}>
                {perfusionValid ? `Circulation · ${perfusionTrend}` : 'Low signal concentration'}
              </span>
            }
            icon={Droplets}
            color="purple"
          />
        </motion.div>

        {isMonitoring && (
          <SessionPhaseBar
            phase={sessionPhase}
            remainingSec={sessionRemainingSec}
            limitSec={300}
          />
        )}

        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.35 }}
          className="mb-8"
        >
          <div className="bg-slate-800/60 border border-slate-700 rounded-2xl p-5 mb-4">
            <p className="text-slate-400 text-sm">Live status</p>
            <p className="text-white text-lg font-medium mt-1">{analysisLabel()}</p>
            <p className="text-slate-500 text-xs mt-2">
              Signal quality {Math.round(signalQualityPct)}% · Confidence {confidenceScore}%
              {faceDetected ? ' · Face detected' : ''}
            </p>
          </div>
          <AdvancedDiagnostics
            debug={debug}
            bufferFill={bufferFill}
            faceStability={faceStability}
            illuminationStability={illuminationStability}
            roiCoverage={roiCoverage}
            fftConfidence={fftConfidence}
            fftPeakBpm={fftPeakBpm}
            framesSent={framesSent}
            framesReceived={framesReceived}
            backendLatencyMs={backendLatencyMs}
            rejectionReason={rejectionReason}
          />
        </motion.div>

        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.5 }}
          className="mb-8"
        >
          <ChartCard title="Live PPG Waveform" subtitle="Centered normalized pulse signal (z-score)">
            {waveformData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={waveformData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148, 163, 184, 0.2)" />
                  <XAxis dataKey="time" stroke="#94a3b8" />
                  <YAxis stroke="#94a3b8" domain={[-2, 2]} tickFormatter={(v) => v.toFixed(1)} />
                  <Tooltip
                    contentStyle={{
                      background: '#0f172a',
                      border: '1px solid rgba(148, 163, 184, 0.2)',
                      borderRadius: '8px',
                    }}
                  />
                  <Line type="monotone" dataKey="signal" stroke="#22d3ee" strokeWidth={2} dot={false} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex items-center justify-center h-64 text-slate-400">
                <p>No waveform data yet. Start live monitoring to capture signal.</p>
              </div>
            )}
          </ChartCard>
        </motion.div>

      </div>
    </MainLayout>
  )
}

export default Monitoring
