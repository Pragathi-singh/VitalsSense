import { useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import { Download, FileText, Calendar, Heart } from 'lucide-react'
import MainLayout from '../layouts/MainLayout'
import { reportsAPI, sessionsAPI } from '../services/api'

const Reports = () => {
  const [sessions, setSessions] = useState([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let mounted = true
    sessionsAPI.getSessions({ limit: 25 }).then((payload) => {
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

  return (
    <MainLayout>
      <div className="space-y-8 pb-12">
        <motion.section initial={{ opacity: 0, y: -16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
          <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
            <div>
              <p className="text-sm text-cyan-200">Reports</p>
              <h1 className="mt-2 text-3xl font-semibold text-white">Printable clinical reports</h1>
              <p className="mt-3 max-w-3xl text-sm leading-7 text-slate-400">
                Download hospital-style PDFs for completed sessions with patient info, vitals summary, waveform snapshots, and AI interpretation.
              </p>
            </div>
            <div className="grid grid-cols-2 gap-3 sm:flex">
              <Metric label="Available" value={sessions.length} icon={FileText} />
              <Metric label="Completed" value={sessions.filter((session) => session.status === 'completed').length} icon={Heart} />
            </div>
          </div>
        </motion.section>

        <div className="grid gap-4">
          {loading ? (
            <div className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 text-slate-400">Loading reports…</div>
          ) : sessions.length ? (
            sessions.map((session) => (
              <div key={session.session_id} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-5 backdrop-blur-xl">
                <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <p className="text-sm font-medium text-white">Session {session.session_id.slice(0, 8)}</p>
                    <p className="mt-1 text-xs text-slate-500 inline-flex items-center gap-2"><Calendar size={14} />{session.start_time ? new Date(session.start_time).toLocaleString() : 'Unknown date'}</p>
                  </div>
                  <div className="flex items-center gap-3">
                    <div className="text-right text-sm text-slate-400">
                      <p className="text-white font-semibold">{Math.round(session.mean_bpm || 0)} bpm</p>
                      <p>Quality {Math.round((session.session_quality || 0) * 100)}%</p>
                    </div>
                    <button
                      type="button"
                      onClick={() => downloadPdf(session)}
                      className="inline-flex items-center gap-2 rounded-2xl bg-gradient-to-r from-cyan-400 to-blue-600 px-4 py-3 text-sm font-semibold text-slate-950 transition hover:brightness-110"
                    >
                      <Download size={16} />
                      PDF
                    </button>
                  </div>
                </div>
              </div>
            ))
          ) : (
            <div className="rounded-[28px] border border-dashed border-white/10 bg-slate-900/70 p-10 text-center text-slate-400">
              No reports are available yet. Complete a monitoring session first.
            </div>
          )}
        </div>
      </div>
    </MainLayout>
  )
}

const Metric = ({ label, value, icon: Icon }) => (
  <div className="rounded-2xl border border-white/10 bg-white/5 px-4 py-3 text-right">
    <p className="text-xs text-slate-500">{label}</p>
    <div className="mt-1 flex items-center justify-end gap-2 text-white">
      <Icon size={15} className="text-cyan-300" />
      <span className="font-semibold">{value}</span>
    </div>
  </div>
)

export default Reports