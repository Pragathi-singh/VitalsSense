import { useEffect, useMemo, useState } from 'react'
import { motion } from 'framer-motion'
import {
  LineChart,
  Line,
  BarChart,
  Bar,
  PieChart,
  Pie,
  Cell,
  ResponsiveContainer,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
} from 'recharts'
import { TrendingUp, Heart, Activity, Shield, Droplets, Wind, Sparkles } from 'lucide-react'
import MainLayout from '../layouts/MainLayout'
import { sessionsAPI } from '../services/api'
import { useAuthStore } from '../store/authStore'

const RANGES = {
  today: 1,
  week: 7,
  month: 30,
  all: Infinity,
}

const Analytics = () => {
  const { healthProfile } = useAuthStore()
  const [sessions, setSessions] = useState([])
  const [loading, setLoading] = useState(true)
  const [range, setRange] = useState('week')

  useEffect(() => {
    let mounted = true
    sessionsAPI.getSessions({ limit: 100 }).then((payload) => {
      if (mounted) setSessions(payload.sessions || [])
    }).catch(() => {
      if (mounted) setSessions([])
    }).finally(() => {
      if (mounted) setLoading(false)
    })
    return () => {
      mounted = false
    }
  }, [])

  const filteredSessions = useMemo(() => {
    const days = RANGES[range] || Infinity
    const cutoff = days === Infinity ? 0 : Date.now() - days * 24 * 60 * 60 * 1000
    return sessions.filter((session) => {
      if (!session.start_time || days === Infinity) return true
      return new Date(session.start_time).getTime() >= cutoff
    })
  }, [sessions, range])

  const series = useMemo(() => filteredSessions.map((session) => ({
    date: session.start_time ? new Date(session.start_time).toLocaleDateString() : session.session_id.slice(0, 8),
    bpm: Math.round(session.mean_bpm || 0),
    quality: Math.round((session.session_quality || 0) * 100),
    // wellness_score is stored as 0..1 — convert to percent for charts
    wellness: Math.round((session.wellness_score || 0) * 100),
  })).reverse(), [filteredSessions])

  const baseline = healthProfile?.restingBPM || 60
  const avgBpm = series.length ? Math.round(series.reduce((sum, item) => sum + item.bpm, 0) / series.length) : baseline
  const avgQuality = series.length ? Math.round(series.reduce((sum, item) => sum + item.quality, 0) / series.length) : null
  const avgWellness = series.length ? Math.round(series.reduce((sum, item) => sum + item.wellness, 0) / series.length) : null
  const totalSessions = series.length

  const chartData = series.length ? series : [{ date: 'No data', bpm: baseline, quality: 0, wellness: 0 }]

  // Distribution buckets for pie charts
  const qualityBuckets = useMemo(() => {
    const counts = { good: 0, fair: 0, poor: 0 }
    series.forEach((s) => {
      if (s.quality >= 70) counts.good += 1
      else if (s.quality >= 45) counts.fair += 1
      else counts.poor += 1
    })
    return [
      { name: 'Good (≥70%)', value: counts.good, color: '#10B981' },
      { name: 'Fair (45–69%)', value: counts.fair, color: '#F59E0B' },
      { name: 'Poor (<45%)', value: counts.poor, color: '#EF4444' },
    ]
  }, [series])

  const wellnessBuckets = useMemo(() => {
    const counts = { good: 0, fair: 0, poor: 0 }
    series.forEach((s) => {
      if (s.wellness >= 70) counts.good += 1
      else if (s.wellness >= 40) counts.fair += 1
      else counts.poor += 1
    })
    return [
      { name: 'Good (≥70%)', value: counts.good, color: '#8B5CF6' },
      { name: 'Fair (40–69%)', value: counts.fair, color: '#06B6D4' },
      { name: 'Poor (<40%)', value: counts.poor, color: '#64748B' },
    ]
  }, [series])

  return (
    <MainLayout>
      <div className="space-y-8 pb-12">
        <motion.section initial={{ opacity: 0, y: -16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
          <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
            <div>
              <p className="text-sm text-cyan-200">Analytics</p>
              <h1 className="mt-2 text-3xl font-semibold text-white">Physiology and recovery trends</h1>
              <p className="mt-3 max-w-3xl text-sm leading-7 text-slate-400">
                Session-level trend analysis built from persisted monitoring records. Charts are driven by stored session summaries rather than invented values.
              </p>
            </div>
            <select
              value={range}
              onChange={(e) => setRange(e.target.value)}
              className="rounded-2xl border border-white/10 bg-white/5 px-4 py-3 text-white outline-none transition focus:border-cyan-400/60"
            >
              <option value="today">Today</option>
              <option value="week">Week</option>
              <option value="month">Month</option>
              <option value="all">All time</option>
            </select>
          </div>
        </motion.section>

        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          {[
            ['Baseline BPM', baseline, Heart],
            ['Average BPM', avgBpm, TrendingUp],
            ['Average quality', avgQuality != null ? `${avgQuality}%` : '--', Shield],
            ['Wellness score', avgWellness != null ? `${avgWellness}%` : '--', Sparkles],
          ].map(([label, value, Icon]) => (
            <motion.div key={label} initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[26px] border border-white/10 bg-slate-900/70 p-6 backdrop-blur-xl">
              <div className="flex items-center justify-between">
                <p className="text-sm text-slate-400">{label}</p>
                <Icon size={18} className="text-cyan-300" />
              </div>
              <p className="mt-4 text-4xl font-semibold text-white">{value}</p>
            </motion.div>
          ))}
        </div>

        <div className="grid gap-6 xl:grid-cols-[1.1fr_0.9fr]">
          <motion.section initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-slate-400">Trend chart</p>
                <h2 className="mt-1 text-xl font-semibold text-white">BPM, quality, and wellness over time</h2>
              </div>
              <Activity className="text-cyan-300" />
            </div>
            <div className="mt-6 h-80">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                  <XAxis dataKey="date" stroke="#94a3b8" />
                  <YAxis stroke="#94a3b8" />
                  <Tooltip contentStyle={{ background: '#020617', border: '1px solid rgba(148,163,184,0.2)', borderRadius: '12px' }} />
                  <Legend />
                  <ReferenceLine y={baseline} stroke="#22d3ee" strokeDasharray="5 5" label={{ value: 'Baseline', position: 'right', fill: '#22d3ee' }} />
                  <Line type="monotone" dataKey="bpm" stroke="#22d3ee" strokeWidth={2.5} dot={{ r: 4 }} name="Average BPM" />
                  <Line type="monotone" dataKey="quality" stroke="#34d399" strokeWidth={2} dot={false} name="Session quality" />
                  <Line type="monotone" dataKey="wellness" stroke="#a78bfa" strokeWidth={2} dot={false} name="Wellness score" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </motion.section>

          <motion.section initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-slate-400">Breakdown</p>
                <h2 className="mt-1 text-xl font-semibold text-white">Session quality and volume</h2>
              </div>
              <Droplets className="text-cyan-300" />
            </div>
            <div className="mt-6 grid grid-cols-2 gap-4 h-80">
              <div className="flex flex-col items-center">
                <ResponsiveContainer width={220} height={160}>
                  <PieChart>
                    <Pie data={qualityBuckets} dataKey="value" nameKey="name" innerRadius={34} outerRadius={64} fill="#22d3ee">
                      {qualityBuckets.map((entry, idx) => (
                        <Cell key={`q-${idx}`} fill={entry.color} />
                      ))}
                    </Pie>
                  </PieChart>
                </ResponsiveContainer>
                <div className="mt-2 space-y-1">
                  {qualityBuckets.map((b) => (
                    <div key={b.name} className="flex items-center gap-2">
                      <span style={{ width: 14, height: 14, background: b.color }} className="rounded" />
                      <span className="text-slate-300 text-sm">{b.name}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="flex flex-col items-center">
                <ResponsiveContainer width={220} height={160}>
                  <PieChart>
                    <Pie data={wellnessBuckets} dataKey="value" nameKey="name" innerRadius={34} outerRadius={64} fill="#a78bfa">
                      {wellnessBuckets.map((entry, idx) => (
                        <Cell key={`w-${idx}`} fill={entry.color} />
                      ))}
                    </Pie>
                  </PieChart>
                </ResponsiveContainer>
                <div className="mt-2 space-y-1">
                  {wellnessBuckets.map((b) => (
                    <div key={b.name} className="flex items-center gap-2">
                      <span style={{ width: 14, height: 14, background: b.color }} className="rounded" />
                      <span className="text-slate-300 text-sm">{b.name}</span>
                    </div>
                  ))}
                </div>
              </div>
              <div className="col-span-2 mt-2">
                <ResponsiveContainer width="100%" height={140}>
                  <BarChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                    <XAxis dataKey="date" stroke="#94a3b8" />
                    <YAxis stroke="#94a3b8" />
                    <Tooltip contentStyle={{ background: '#020617', border: '1px solid rgba(148,163,184,0.2)', borderRadius: '12px' }} />
                    <Bar dataKey="quality" fill="#22d3ee" radius={[6, 6, 0, 0]} name="Quality" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </motion.section>
        </div>

        <motion.section initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-slate-400">Current snapshot</p>
              <h2 className="mt-1 text-xl font-semibold text-white">Latest session metrics</h2>
            </div>
            <Wind className="text-cyan-300" />
          </div>
          <div className="mt-6 overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-white/10 text-slate-500">
                  <th className="px-4 py-3">Date</th>
                  <th className="px-4 py-3">BPM</th>
                  <th className="px-4 py-3">Quality</th>
                  <th className="px-4 py-3">Wellness</th>
                </tr>
              </thead>
              <tbody>
                {chartData.slice().reverse().map((row) => (
                  <tr key={row.date} className="border-b border-white/5 text-slate-300">
                    <td className="px-4 py-3">{row.date}</td>
                    <td className="px-4 py-3">{row.bpm} bpm</td>
                    <td className="px-4 py-3">{row.quality}%</td>
                    <td className="px-4 py-3">{row.wellness}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-5 text-xs text-slate-500">
            {loading ? 'Loading persisted session data…' : `${totalSessions} sessions included in the selected range.`}
          </p>
        </motion.section>
      </div>
    </MainLayout>
  )
}

export default Analytics
