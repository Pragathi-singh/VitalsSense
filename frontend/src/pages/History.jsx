import { useEffect, useMemo, useState } from 'react'
import { motion } from 'framer-motion'
import { Search, Filter, Download, Clock, Heart, TrendingUp, FileText } from 'lucide-react'
import MainLayout from '../layouts/MainLayout'
import { reportsAPI, sessionsAPI } from '../services/api'

const PAGE_SIZE = 8

const parseSummary = (session) => {
  if (!session?.ai_summary) return 'No AI summary available yet.'
  try {
    const parsed = typeof session.ai_summary === 'string' ? JSON.parse(session.ai_summary) : session.ai_summary
    return parsed?.session_summary || parsed?.gemini_summary || parsed?.analysis || 'AI summary available.'
  } catch {
    return String(session.ai_summary).slice(0, 180)
  }
}

const History = () => {
  const [sessions, setSessions] = useState([])
  const [loading, setLoading] = useState(true)
  const [searchTerm, setSearchTerm] = useState('')
  const [statusFilter, setStatusFilter] = useState('all')
  const [page, setPage] = useState(1)
  const [selectedSessionId, setSelectedSessionId] = useState(null)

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

  const filtered = useMemo(() => {
    const query = searchTerm.trim().toLowerCase()
    return sessions.filter((session) => {
      const matchesSearch = !query || [session.session_id, session.status, session.affect_state]
        .filter(Boolean)
        .some((value) => String(value).toLowerCase().includes(query))
      const matchesStatus = statusFilter === 'all' || session.status === statusFilter
      return matchesSearch && matchesStatus
    })
  }, [sessions, searchTerm, statusFilter])

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE))
  const currentPage = Math.min(page, totalPages)
  const paginated = filtered.slice((currentPage - 1) * PAGE_SIZE, currentPage * PAGE_SIZE)
  const selectedSession = sessions.find((session) => session.session_id === selectedSessionId) || filtered[0] || null

  useEffect(() => {
    if (!selectedSessionId && filtered[0]) setSelectedSessionId(filtered[0].session_id)
  }, [filtered, selectedSessionId])

  const downloadPdf = async (session) => {
    const blob = await reportsAPI.downloadSessionPdf(session.session_id)
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `VitalSense-${session.session_id.slice(0, 8)}.pdf`
    document.body.appendChild(link)
    link.click()
    link.remove()
    URL.revokeObjectURL(url)
  }

  const compareValue = useMemo(() => {
    if (!selectedSession || filtered.length < 2) return null
    const other = filtered.find((session) => session.session_id !== selectedSession.session_id)
    if (!other) return null
    return {
      bpmDelta: Math.round((selectedSession.mean_bpm || 0) - (other.mean_bpm || 0)),
      qualityDelta: Math.round(((selectedSession.session_quality || 0) - (other.session_quality || 0)) * 100),
    }
  }, [filtered, selectedSession])

  return (
    <MainLayout>
      <div className="space-y-8 pb-12">
        <motion.section initial={{ opacity: 0, y: -16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
          <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
            <div>
              <p className="text-sm text-cyan-200">Session history</p>
              <h1 className="mt-2 text-3xl font-semibold text-white">All monitored sessions</h1>
              <p className="mt-3 max-w-3xl text-sm leading-7 text-slate-400">
                Search, filter, compare, and export completed monitoring sessions with persistent AI summaries.
              </p>
            </div>
            <div className="grid grid-cols-2 gap-3 sm:flex">
              <Stat label="Sessions" value={filtered.length} />
              <Stat label="Completed" value={sessions.filter((session) => session.status === 'completed').length} />
            </div>
          </div>
        </motion.section>

        <div className="grid gap-4 lg:grid-cols-[1fr_auto_auto]">
          <label className="relative block">
            <Search className="pointer-events-none absolute left-4 top-1/2 -translate-y-1/2 text-slate-500" size={18} />
            <input
              value={searchTerm}
              onChange={(e) => {
                setSearchTerm(e.target.value)
                setPage(1)
              }}
              placeholder="Search session id, status, or affect state"
              className="w-full rounded-2xl border border-white/10 bg-slate-900/70 py-3 pl-11 pr-4 text-white outline-none transition focus:border-cyan-400/60"
            />
          </label>
          <select
            value={statusFilter}
            onChange={(e) => {
              setStatusFilter(e.target.value)
              setPage(1)
            }}
            className="rounded-2xl border border-white/10 bg-slate-900/70 px-4 py-3 text-white outline-none transition focus:border-cyan-400/60"
          >
            <option value="all">All statuses</option>
            <option value="completed">Completed</option>
            <option value="active">Active</option>
            <option value="failed">Failed</option>
          </select>
          <button className="inline-flex items-center justify-center gap-2 rounded-2xl border border-white/10 bg-white/5 px-5 py-3 text-sm font-medium text-white transition hover:bg-white/10">
            <Filter size={16} />
            Filters
          </button>
        </div>

        <div className="grid gap-6 xl:grid-cols-[1.1fr_0.9fr]">
          <motion.section initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
            {loading ? (
              <div className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 text-slate-400">Loading sessions…</div>
            ) : paginated.length ? (
              paginated.map((session) => {
                const active = selectedSession?.session_id === session.session_id
                return (
                  <button
                    key={session.session_id}
                    type="button"
                    onClick={() => setSelectedSessionId(session.session_id)}
                    className={`w-full rounded-[28px] border p-5 text-left transition ${active ? 'border-cyan-400/40 bg-cyan-400/10' : 'border-white/10 bg-slate-900/70 hover:bg-white/5'}`}
                  >
                    <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
                      <div>
                        <div className="flex items-center gap-3">
                          <div className="rounded-2xl bg-cyan-400/10 p-3 text-cyan-200"><FileText size={18} /></div>
                          <div>
                            <p className="text-sm font-medium text-white">Session {session.session_id.slice(0, 8)}</p>
                            <p className="mt-1 text-xs text-slate-500">{session.start_time ? new Date(session.start_time).toLocaleString() : 'Unknown date'}</p>
                          </div>
                        </div>
                        <p className="mt-4 max-w-2xl text-sm leading-6 text-slate-300">{parseSummary(session)}</p>
                      </div>
                      <div className="grid grid-cols-2 gap-3 text-right sm:min-w-56 sm:grid-cols-1">
                        <SessionStat label="Average BPM" value={`${Math.round(session.mean_bpm || 0)} bpm`} />
                        <SessionStat label="Quality" value={`${Math.round((session.session_quality || 0) * 100)}%`} />
                        <SessionStat label="Wellness" value={`${Math.round(session.wellness_score || 0)}%`} />
                        <SessionStat label="State" value={session.affect_state || session.status || 'completed'} />
                      </div>
                    </div>
                    <div className="mt-4 flex items-center justify-between gap-3 text-xs text-slate-500">
                      <span className="inline-flex items-center gap-2"><Clock size={14} />{session.end_time ? new Date(session.end_time).toLocaleString() : 'In progress'}</span>
                      <span className="inline-flex items-center gap-2"><TrendingUp size={14} />{session.num_frames || 0} frames</span>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation()
                          downloadPdf(session)
                        }}
                        className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/5 px-3 py-1.5 text-white transition hover:bg-white/10"
                      >
                        <Download size={14} /> PDF
                      </button>
                    </div>
                  </button>
                )
              })
            ) : (
              <div className="rounded-[28px] border border-dashed border-white/10 bg-slate-900/70 p-10 text-center text-slate-400">
                No sessions match your current filters.
              </div>
            )}

            {filtered.length > PAGE_SIZE && (
              <div className="flex items-center justify-between rounded-[28px] border border-white/10 bg-slate-900/70 px-5 py-4 text-sm text-slate-400">
                <button disabled={currentPage === 1} onClick={() => setPage((value) => Math.max(1, value - 1))} className="disabled:opacity-40">Previous</button>
                <span>Page {currentPage} of {totalPages}</span>
                <button disabled={currentPage === totalPages} onClick={() => setPage((value) => Math.min(totalPages, value + 1))} className="disabled:opacity-40">Next</button>
              </div>
            )}
          </motion.section>

          <motion.aside initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
            <div className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
              <p className="text-sm text-slate-400">Selected session</p>
              <h2 className="mt-2 text-xl font-semibold text-white">Overview</h2>
              {selectedSession ? (
                <div className="mt-5 space-y-3 text-sm text-slate-300">
                  <Detail label="Session ID" value={selectedSession.session_id} />
                  <Detail label="Mean BPM" value={`${Math.round(selectedSession.mean_bpm || 0)} bpm`} />
                  <Detail label="Session quality" value={`${Math.round((selectedSession.session_quality || 0) * 100)}%`} />
                  <Detail label="Wellness score" value={`${Math.round(selectedSession.wellness_score || 0)}%`} />
                  <Detail label="AI summary" value={parseSummary(selectedSession)} />
                </div>
              ) : (
                <p className="mt-4 text-sm text-slate-400">Pick a session to inspect it here.</p>
              )}
            </div>

            <div className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
              <p className="text-sm text-slate-400">Comparison preview</p>
              <h2 className="mt-2 text-xl font-semibold text-white">Against another session</h2>
              {compareValue ? (
                <div className="mt-5 space-y-3 text-sm text-slate-300">
                  <Detail label="BPM delta" value={`${compareValue.bpmDelta > 0 ? '+' : ''}${compareValue.bpmDelta} bpm`} />
                  <Detail label="Quality delta" value={`${compareValue.qualityDelta > 0 ? '+' : ''}${compareValue.qualityDelta}%`} />
                </div>
              ) : (
                <p className="mt-4 text-sm text-slate-400">Compare requires at least two filtered sessions.</p>
              )}
            </div>
          </motion.aside>
        </div>
      </div>
    </MainLayout>
  )
}

const Stat = ({ label, value }) => (
  <div className="rounded-2xl border border-white/10 bg-white/5 px-4 py-3 text-right">
    <p className="text-xs text-slate-500">{label}</p>
    <p className="mt-1 text-lg font-semibold text-white">{value}</p>
  </div>
)

const SessionStat = ({ label, value }) => (
  <div>
    <p className="text-[11px] uppercase tracking-wide text-slate-500">{label}</p>
    <p className="mt-1 text-sm font-semibold text-white">{value}</p>
  </div>
)

const Detail = ({ label, value }) => (
  <div className="rounded-2xl border border-white/8 bg-white/5 px-4 py-3">
    <p className="text-xs text-slate-500">{label}</p>
    <p className="mt-1 text-sm text-white break-words">{value}</p>
  </div>
)

export default History
