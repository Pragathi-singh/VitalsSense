import { useEffect, useMemo, useState } from 'react'
import { motion } from 'framer-motion'
import { Brain, Heart, ShieldAlert, TrendingUp, Activity } from 'lucide-react'
import MainLayout from '../layouts/MainLayout'
import { insightsAPI, sessionsAPI } from '../services/api'
import useSessionStore from '../stores/sessionStore'

const toPercent = (value) => {
  if (value == null || Number.isNaN(Number(value))) return null
  const numeric = Number(value)
  return numeric <= 1 ? Math.round(numeric * 100) : Math.round(numeric)
}

const sentenceCase = (text) => {
  if (!text) return ''
  return String(text).replace(/[_-]+/g, ' ').replace(/\b\w/g, (char) => char.toUpperCase())
}

const cleanSummary = (analysis) => {
  if (!analysis) return 'No completed session is available yet.'
  if (typeof analysis === 'string') return analysis

  const metrics = analysis.metrics || {}
  const insights = Array.isArray(analysis.insights) ? analysis.insights : []
  const recommendations = Array.isArray(analysis.recommendations) ? analysis.recommendations : []

  const lines = []
  if (analysis.status === 'insufficient_signal') {
    lines.push('The session does not have enough clean signal for a reliable interpretation.')
  } else if (metrics.mean_bpm != null) {
    lines.push(`The session heart rate averaged ${Math.round(metrics.mean_bpm)} BPM${metrics.min_bpm != null && metrics.max_bpm != null ? `, ranging from ${Math.round(metrics.min_bpm)} to ${Math.round(metrics.max_bpm)} BPM` : ''}.`)
  }

  if (metrics.mean_confidence != null) {
    const confidence = toPercent(metrics.mean_confidence)
    if (confidence != null) lines.push(`The average confidence was ${confidence}%.`)
  }

  if (metrics.session_quality != null) {
    const quality = toPercent(metrics.session_quality)
    if (quality != null) lines.push(`Signal quality was ${quality}%.`)
  }

  const summaryText = analysis.session_summary || analysis.gemini_summary || analysis.message
  if (summaryText && typeof summaryText === 'string') lines.push(summaryText)

  if (insights.length) {
    const topInsight = insights[0]
    const insightText = topInsight?.message || topInsight?.summary || topInsight?.detail
    if (insightText) lines.push(insightText)
  }

  if (!lines.length && recommendations.length) {
    lines.push('Review the recommendations below for practical next steps.')
  }

  return lines.join(' ')
}

const Insights = () => {
  const liveInsights = useSessionStore((s) => s.aiInsights)
  const currentSession = useSessionStore((s) => s.currentSession)
  const [analysis, setAnalysis] = useState(null)
  const [session, setSession] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let mounted = true
    const load = async () => {
      try {
        if (liveInsights && currentSession?.id) {
          if (mounted) {
            setAnalysis(liveInsights)
            setSession({ session_id: currentSession.id, status: currentSession.status || 'active' })
          }
          return
        }

        const sessionsPayload = await sessionsAPI.getSessions({ limit: 10 })
        const latest = (sessionsPayload.sessions || []).find((item) => item.status === 'completed') || sessionsPayload.sessions?.[0]
        if (!latest) {
          if (mounted) {
            setAnalysis(null)
            setSession(null)
          }
          return
        }

        const response = await insightsAPI.getSessionInsights(latest.session_id)
        if (mounted) {
          setAnalysis(response.analysis)
          setSession(latest)
        }
      } catch {
        if (mounted) {
          setAnalysis(null)
          setSession(null)
        }
      } finally {
        if (mounted) setLoading(false)
      }
    }
    load()
    return () => {
      mounted = false
    }
  }, [liveInsights, currentSession?.id, currentSession?.status])

  const metrics = useMemo(() => {
    const normalized = analysis?.metrics || analysis || {}
    return [
      ['Average BPM', Math.round(normalized.mean_bpm || normalized.avg_bpm || 0)],
      ['Confidence', Math.round((normalized.mean_confidence || normalized.confidence || 0) * 100) || Math.round(normalized.mean_confidence || 0)],
      ['Session quality', Math.round((normalized.session_quality || 0) * 100) || Math.round(normalized.session_quality || 0)],
      ['Duration', Math.round(normalized.duration_seconds || 0)],
    ]
  }, [analysis])

  const recommendations = analysis?.recommendations || []
  const insights = analysis?.insights || []
  const metricsSource = analysis?.metrics || analysis || {}

  if (loading) {
    return (
      <MainLayout>
        <div className="flex min-h-[70vh] items-center justify-center text-slate-400">Loading personalized insights…</div>
      </MainLayout>
    )
  }

  return (
    <MainLayout>
      <div className="space-y-8 pb-12">
        <motion.section initial={{ opacity: 0, y: -16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
          <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
            <div>
              <p className="text-sm text-cyan-200">AI insights</p>
              <h1 className="mt-2 text-3xl font-semibold text-white">Session interpretation and recovery context</h1>
            </div>
            <div className="rounded-2xl border border-white/10 bg-white/5 px-4 py-3 text-sm text-slate-300">
              {session ? `Session ${session.session_id.slice(0, 8)}` : 'No completed session selected'}
            </div>
          </div>
        </motion.section>

        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          {metrics.map(([label, value]) => (
            <motion.div key={label} initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[26px] border border-white/10 bg-slate-900/70 p-6 backdrop-blur-xl">
              <div className="flex items-center justify-between">
                <p className="text-sm text-slate-400">{label}</p>
                <Activity size={18} className="text-cyan-300" />
              </div>
              <p className="mt-4 text-4xl font-semibold text-white">{Number.isFinite(value) ? value : value || '--'}</p>
            </motion.div>
          ))}
        </div>

        <div className="grid gap-6 lg:grid-cols-[1.05fr_0.95fr]">
          <motion.section initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
            <div className="flex items-center gap-3">
              <Brain className="text-cyan-300" size={20} />
              <h2 className="text-xl font-semibold text-white">Session summary</h2>
            </div>
              <p className="mt-5 max-w-4xl text-sm leading-7 text-slate-300">{cleanSummary(analysis)}</p>

            {insights.length > 0 && (
              <div className="mt-6 space-y-3">
                {insights.map((item, index) => (
                  <div key={index} className="rounded-2xl border border-white/8 bg-white/5 p-4 text-sm text-slate-300">
                      <p className="font-medium text-white">{sentenceCase(item.title || item.category || `Insight ${index + 1}`)}</p>
                      <p className="mt-1 leading-6">{item.message || item.summary || item.detail || String(item)}</p>
                  </div>
                ))}
              </div>
            )}
          </motion.section>

          <motion.section initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
            <div className="flex items-center gap-3">
              <TrendingUp className="text-emerald-300" size={20} />
              <h2 className="text-xl font-semibold text-white">Recommendations</h2>
            </div>
            <div className="mt-5 space-y-3">
              {recommendations.length ? recommendations.map((item, index) => (
                <div key={index} className="rounded-2xl border border-white/8 bg-white/5 p-4 text-sm text-slate-300">
                  <p className="font-medium text-white">{sentenceCase(item.title || item.category || `Recommendation ${index + 1}`)}</p>
                  <p className="mt-1 leading-6">{item.action || item.message || item.summary || item.tips?.join?.(' ') || 'No detail available.'}</p>
                </div>
              )) : (
                <div className="rounded-2xl border border-dashed border-white/10 bg-white/5 p-6 text-sm text-slate-400">
                  No recommendations available yet.
                </div>
              )}
            </div>
          </motion.section>
        </div>

        <motion.section initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
            {[
              ['Cardiovascular status', `Average BPM ${metricsSource?.mean_bpm != null ? Math.round(metricsSource.mean_bpm) : '--'}`, Heart],
              ['Signal quality', metricsSource?.session_quality != null ? `${toPercent(metricsSource.session_quality)}% quality` : 'Motion, lighting, and temporal stability', ShieldAlert],
              ['Recovery analysis', metricsSource?.duration_seconds != null ? `${Math.round(metricsSource.duration_seconds)} seconds monitored` : 'Comparison against prior sessions', TrendingUp],
              ['Wellness context', 'Medical history and lifestyle factors', Brain],
            ].map(([title, desc, Icon]) => (
              <div key={title} className="rounded-2xl border border-white/8 bg-white/5 p-5">
                <Icon size={18} className="text-cyan-300" />
                <h3 className="mt-4 text-base font-semibold text-white">{title}</h3>
                <p className="mt-2 text-sm leading-6 text-slate-400">{desc}</p>
              </div>
            ))}
          </div>
        </motion.section>
      </div>
    </MainLayout>
  )
}

export default Insights
