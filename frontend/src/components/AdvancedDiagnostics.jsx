import { useState } from 'react'
import { ChevronDown, ChevronUp } from 'lucide-react'
import { LineChart, Line, ResponsiveContainer, XAxis, YAxis, CartesianGrid, Tooltip } from 'recharts'

const AdvancedDiagnostics = ({
  debug,
  bufferFill,
  faceStability,
  illuminationStability,
  roiCoverage,
  fftConfidence,
  fftPeakBpm,
  framesSent,
  framesReceived,
  backendLatencyMs,
  rejectionReason,
}) => {
  const [open, setOpen] = useState(false)

  return (
    <div className="rounded-2xl border border-slate-700/80 bg-slate-900/40 overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="w-full flex items-center justify-between px-5 py-4 text-left hover:bg-slate-800/50"
      >
        <span className="text-sm font-medium text-slate-300">Advanced Diagnostics</span>
        {open ? <ChevronUp className="text-slate-400" size={18} /> : <ChevronDown className="text-slate-400" size={18} />}
      </button>
      {open && (
        <div className="px-5 pb-5 grid grid-cols-1 lg:grid-cols-2 gap-4 border-t border-slate-800">
          <div className="grid grid-cols-2 gap-2 text-sm">
            <Stat label="Buffer" value={`${bufferFill}%`} />
            <Stat label="Face stability" value={`${Math.round((faceStability || 0) * 100)}%`} />
            <Stat label="Lighting" value={`${Math.round((illuminationStability || 0) * 100)}%`} />
            <Stat label="ROI coverage" value={`${Math.round((roiCoverage || 0) * 100)}%`} />
            <Stat label="FFT confidence" value={`${Math.round((fftConfidence || 0) * 100)}%`} />
            <Stat label="FFT peak" value={fftPeakBpm ? `${Math.round(fftPeakBpm)} bpm` : '—'} />
            <Stat label="Frames" value={`${framesReceived}/${framesSent}`} />
            <Stat label="Latency" value={backendLatencyMs ? `${backendLatencyMs} ms` : '—'} />
            <p className="col-span-2 text-slate-400 text-xs mt-2">
              Rejection: <span className="text-slate-200">{rejectionReason || '—'}</span>
            </p>
          </div>
          {debug?.filtered_signal?.length > 0 && (
            <MiniChart title="Filtered trace" data={debug.filtered_signal} color="#22d3ee" />
          )}
          {debug?.fft_freqs?.length > 0 && (
            <MiniChart
              title="FFT spectrum"
              data={debug.fft_mags}
              labels={debug.fft_freqs}
              color="#f97316"
            />
          )}
        </div>
      )}
    </div>
  )
}

const Stat = ({ label, value }) => (
  <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800">
    <p className="text-[10px] uppercase text-slate-500">{label}</p>
    <p className="text-white font-semibold mt-1">{value}</p>
  </div>
)

const MiniChart = ({ title, data, labels, color }) => {
  const points = data.map((v, i) => ({
    t: labels ? Number(labels[i]).toFixed(2) : i + 1,
    v: Number(v),
  }))
  return (
    <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800">
      <p className="text-xs text-slate-400 mb-2">{title}</p>
      <ResponsiveContainer width="100%" height={140}>
        <LineChart data={points}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
          <XAxis dataKey="t" tick={false} />
          <YAxis tick={false} />
          <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155' }} />
          <Line type="monotone" dataKey="v" stroke={color} strokeWidth={2} dot={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

export default AdvancedDiagnostics
