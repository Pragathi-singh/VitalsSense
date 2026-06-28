import { useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { motion } from 'framer-motion'
import {
  Activity,
  Heart,
  TrendingUp,
  Clock,
  Brain,
  FileText,
  ArrowRight,
  AlertCircle,
  Sparkles,
} from 'lucide-react'
import { useAuthStore } from '../store/authStore'
import { sessionsAPI } from '../services/api'
import MainLayout from '../layouts/MainLayout'

const parseSummary = (session) => {
  if (!session?.ai_summary) return 'No AI summary available yet.'
  try {
    const parsed = typeof session.ai_summary === 'string' ? JSON.parse(session.ai_summary) : session.ai_summary
    return parsed?.session_summary || parsed?.gemini_summary || parsed?.analysis || 'AI summary available.'
  } catch {
    return String(session.ai_summary).slice(0, 220)
  }
}

const Dashboard = () => {
  const navigate = useNavigate()
  const { user, healthProfile } = useAuthStore()
  const [sessions, setSessions] = useState([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let mounted = true
    const load = async () => {
      try {
        const payload = await sessionsAPI.getSessions({ limit: 12 })
        if (mounted) setSessions(payload.sessions || [])
      } catch {
        if (mounted) setSessions([])
      } finally {
        if (mounted) setLoading(false)
      }
    }
    load()
    return () => {
      mounted = false
    }
  }, [])

  const latestSession = sessions[0] || null
  const completedSessions = sessions.filter((session) => session.status === 'completed')
  const avgBpm = completedSessions.length
    ? Math.round(completedSessions.reduce((sum, session) => sum + (session.mean_bpm || 0), 0) / completedSessions.length)
    : null
  const avgQuality = completedSessions.length
    ? Math.round(
        completedSessions.reduce((sum, session) => sum + ((session.session_quality || session.wellness_score || 0) * 100), 0) /
          completedSessions.length,
      )
    : null
  const wellnessScore = latestSession?.wellness_score ?? (latestSession?.session_quality ? Math.round(latestSession.session_quality * 100) : null)
  const sessionTrend = useMemo(() => {
    const bpms = completedSessions.map((session) => session.mean_bpm || 0).filter(Boolean)
    if (bpms.length < 2) return 'insufficient'
    const first = bpms.slice(0, 3).reduce((sum, value) => sum + value, 0) / Math.min(3, bpms.length)
    const last = bpms.slice(-3).reduce((sum, value) => sum + value, 0) / Math.min(3, bpms.length)
    if (Math.abs(last - first) <= 3) return 'stable'
    return last < first ? 'improving' : 'elevated'
  }, [completedSessions])

  const latestSummary = parseSummary(latestSession)

  const cards = [
    {
      title: 'Wellness score',
      value: wellnessScore != null ? `${Math.round(wellnessScore)}%` : '--',
      icon: Sparkles,
      note: latestSession ? `Session ${latestSession.session_id.slice(0, 8)}` : 'Awaiting first completed session',
    },
    {
      title: 'Average BPM',
      icon: Heart,
      note: 'Computed from completed sessions only',
    },
    {
      title: 'Session quality',
      value: avgQuality != null ? `${avgQuality}%` : '--',
      icon: Activity,
      note: 'Derived from confidence, signal quality, and motion stability',
    },
    {
      title: 'Total sessions',
      value: `${completedSessions.length}`,
      icon: Clock,
      note: 'Persisted session history',
    },
  ]

  const recommendations = [
    latestSession?.session_quality != null && latestSession.session_quality < 0.6
      ? 'Improve lighting and keep the face centered for more stable signal quality.'
      : 'Continue regular monitoring to build a stronger baseline.',
    healthProfile?.sleep_quality && healthProfile.sleep_quality !== 'Excellent'
      ? 'Sleep consistency can improve recovery trends and HRV interpretation.'
      : 'Your profile is ready for trend-based monitoring.',
    'Open AI Insights to review session-specific interpretation and anomaly detection.',
  ]

  return (
    <MainLayout>
      <div className="space-y-8 pb-12">
        <motion.section initial={{ opacity: 0, y: -16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
          <div className="flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
            <div>
              <p className="text-sm text-cyan-200">Executive overview</p>
              <h1 className="mt-2 text-3xl font-semibold text-white">Welcome back, {user?.name || 'Patient'}</h1>
            </div>
            <button
              type="button"
              onClick={() => navigate('/monitoring')}
              className="inline-flex items-center gap-2 rounded-2xl bg-gradient-to-r from-cyan-400 to-blue-600 px-5 py-3 font-semibold text-slate-950 transition hover:brightness-110"
            >
              Start monitoring
              <ArrowRight size={17} />
            </button>
          </div>
        </motion.section>

        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          {cards.map((card, index) => {
            const Icon = card.icon
            return (
              <motion.div
                key={card.title}
                initial={{ opacity: 0, y: 18 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: 0.05 * index }}
                className="rounded-[26px] border border-white/10 bg-slate-900/70 p-6 backdrop-blur-xl"
              >
                <div className="flex items-center justify-between">
                  <p className="text-sm text-slate-400">{card.title}</p>
                  <Icon className="text-cyan-300" size={18} />
                </div>
                <p className="mt-4 text-4xl font-semibold text-white">{card.value}</p>
                <p className="mt-2 text-xs leading-5 text-slate-500">{card.note}</p>
              </motion.div>
            )
          })}
        </div>

        <div className="grid gap-6 lg:grid-cols-[1.15fr_0.85fr]">
          <motion.section initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-slate-400">Latest session</p>
                <h2 className="mt-1 text-xl font-semibold text-white">AI summary</h2>
              </div>
              <Brain className="text-cyan-300" />
            </div>

            <div className="mt-6 space-y-4">
              {latestSession ? (
                <>
                  <div className="grid gap-4 sm:grid-cols-3">
                    <Info label="Average BPM" value={Math.round(latestSession.mean_bpm || 0)} unit="bpm" />
                    <Info label="Signal quality" value={Math.round((latestSession.session_quality || 0) * 100)} unit="%" />
                    <Info label="Status" value={latestSession.status || 'completed'} />
                  </div>
                  <div className="rounded-3xl border border-white/8 bg-white/5 p-5">
                    <p className="text-sm text-slate-400">Summary preview</p>
                    <p className="mt-2 text-sm leading-7 text-slate-200">{latestSummary}</p>
                  </div>
                </>
              ) : (
                <div className="rounded-3xl border border-dashed border-white/10 bg-white/5 p-8 text-sm text-slate-400">
                  No completed session yet. Start monitoring to generate the first AI summary.
                </div>
              )}
            </div>
          </motion.section>

          <motion.section initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-slate-400">Trend state</p>
                <h2 className="mt-1 text-xl font-semibold text-white">Recovery and consistency</h2>
              </div>
              <TrendingUp className="text-emerald-300" />
            </div>

            <div className="mt-6 space-y-4">
              <TrendRow label="BPM pattern" value={sessionTrend} />
              <TrendRow label="Sleep quality" value={healthProfile?.sleep_quality || 'Not set'} />
              <TrendRow label="Stress level" value={healthProfile?.stress_level || 'Not set'} />
              <TrendRow label="Activity level" value={healthProfile?.activityLevel || 'Not set'} />
            </div>

            <div className="mt-6 rounded-3xl border border-amber-400/15 bg-amber-400/10 p-5">
              <p className="text-sm font-medium text-amber-100">Recommendations</p>
              <ul className="mt-3 space-y-2 text-sm leading-6 text-amber-50/90">
                {recommendations.map((item) => (
                  <li key={item} className="flex gap-2">
                    <AlertCircle size={16} className="mt-0.5 shrink-0 text-amber-200" />
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            </div>
          </motion.section>
        </div>

        <div className="grid gap-6 lg:grid-cols-2">
          <motion.section initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
            <div className="flex items-center justify-between">
              <h2 className="text-xl font-semibold text-white">Recent sessions</h2>
              <button onClick={() => navigate('/history')} className="text-sm text-cyan-300 hover:text-cyan-200">
                View history
              </button>
            </div>
            <div className="mt-5 space-y-3">
              {(loading ? [] : sessions.slice(0, 5)).map((session) => (
                <button
                  key={session.session_id}
                  type="button"
                  onClick={() => navigate(`/history?session=${session.session_id}`)}
                  className="w-full rounded-2xl border border-white/8 bg-white/5 p-4 text-left transition hover:bg-white/10"
                >
                  <div className="flex items-center justify-between gap-4">
                    <div>
                      <p className="text-sm font-medium text-white">Session {session.session_id.slice(0, 8)}</p>
                      <p className="mt-1 text-xs text-slate-500">{session.start_time ? new Date(session.start_time).toLocaleString() : 'Unknown date'}</p>
                    </div>
                    <div className="text-right">
                      <p className="text-sm font-semibold text-white">{Math.round(session.mean_bpm || 0)} bpm</p>
                      <p className="text-xs text-slate-500">Quality {Math.round((session.session_quality || 0) * 100)}%</p>
                    </div>
                  </div>
                </button>
              ))}
              {!loading && sessions.length === 0 && (
                <div className="rounded-2xl border border-dashed border-white/10 bg-white/5 p-6 text-sm text-slate-400">
                  No sessions yet.
                </div>
              )}
            </div>
          </motion.section>

          <motion.section initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
            <div className="flex items-center justify-between">
              <h2 className="text-xl font-semibold text-white">Quick actions</h2>
              <FileText className="text-cyan-300" />
            </div>
            <div className="mt-5 grid gap-3 sm:grid-cols-2">
              {[
                ['Medical profile', '/profile'],
                ['AI insights', '/insights'],
                ['Analytics', '/analytics'],
                ['PDF reports', '/reports'],
              ].map(([label, path]) => (
                <button
                  key={label}
                  type="button"
                  onClick={() => navigate(path)}
                  className="rounded-2xl border border-white/8 bg-white/5 px-4 py-4 text-left transition hover:bg-white/10"
                >
                  <p className="text-sm font-medium text-white">{label}</p>
                  <p className="mt-1 text-xs text-slate-500">Open the connected {label.toLowerCase()} workspace.</p>
                </button>
              ))}
            </div>
          </motion.section>
        </div>
      </div>
    </MainLayout>
  )
}

const Info = ({ label, value, unit }) => (
  <div className="rounded-3xl border border-white/8 bg-white/5 p-4">
    <p className="text-xs text-slate-500">{label}</p>
    <p className="mt-2 text-2xl font-semibold text-white">{value}{unit ? <span className="ml-1 text-sm text-slate-400">{unit}</span> : null}</p>
  </div>
)

const TrendRow = ({ label, value }) => (
  <div className="flex items-center justify-between rounded-2xl border border-white/8 bg-white/5 px-4 py-3">
    <span className="text-sm text-slate-400">{label}</span>
    <span className="text-sm font-medium text-white">{String(value)}</span>
  </div>
)

export default Dashboard
