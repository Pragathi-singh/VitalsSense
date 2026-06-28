const PHASES = [
  { id: 'initializing', label: 'Initializing' },
  { id: 'stabilizing', label: 'Stabilizing' },
  { id: 'analyzing', label: 'Analyzing' },
  { id: 'completed', label: 'Completed' },
]

export function resolveSessionPhase({ isMonitoring, sessionDuration, bufferFill, sessionRemainingSec }) {
  if (!isMonitoring) return 'idle'
  if (sessionRemainingSec <= 0) return 'completed'
  if (sessionDuration < 12 || bufferFill < 15) return 'initializing'
  if (bufferFill < 75 || sessionDuration < 75) return 'stabilizing'
  return 'analyzing'
}

const SessionPhaseBar = ({ phase, remainingSec, limitSec = 300 }) => {
  const activeIdx = PHASES.findIndex((p) => p.id === phase)
  const pct = Math.round(((limitSec - remainingSec) / limitSec) * 100)

  return (
    <div className="mb-6 p-4 rounded-2xl bg-slate-900/60 border border-slate-700/80">
      <div className="flex justify-between items-center mb-3">
        <span className="text-xs uppercase tracking-widest text-slate-500">Session progress</span>
        <span className="text-cyan-400 font-mono text-sm">
          {Math.floor(remainingSec / 60)}:{String(remainingSec % 60).padStart(2, '0')} / 5:00
        </span>
      </div>
      <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden mb-4">
        <div
          className="h-full bg-gradient-to-r from-cyan-500 to-teal-400 transition-all duration-500"
          style={{ width: `${Math.min(100, pct)}%` }}
        />
      </div>
      <div className="flex justify-between gap-2">
        {PHASES.map((p, i) => (
          <div key={p.id} className="flex-1 text-center">
            <div
              className={`h-2 rounded-full mb-1 ${
                i <= activeIdx && phase !== 'idle' ? 'bg-cyan-500' : 'bg-slate-700'
              }`}
            />
            <span
              className={`text-[10px] uppercase tracking-wide ${
                p.id === phase ? 'text-cyan-400 font-semibold' : 'text-slate-500'
              }`}
            >
              {p.label}
            </span>
          </div>
        ))}
      </div>
    </div>
  )
}

export default SessionPhaseBar
