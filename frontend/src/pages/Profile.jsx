import { useEffect, useMemo, useState } from 'react'
import { motion } from 'framer-motion'
import {
  User,
  Heart,
  Activity,
  Save,
  Calendar,
  Shield,
  FileText,
  TrendingUp,
} from 'lucide-react'
import { useAuthStore } from '../store/authStore'
import { sessionsAPI } from '../services/api'
import MainLayout from '../layouts/MainLayout'

const Profile = () => {
  const { user, healthProfile, updateHealthProfile } = useAuthStore()
  const [form, setForm] = useState(healthProfile || {})
  const [sessions, setSessions] = useState([])
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    setForm(healthProfile || {})
  }, [healthProfile])

  useEffect(() => {
    let mounted = true
    sessionsAPI.getSessions({ limit: 25 }).then((payload) => {
      if (mounted) setSessions(payload.sessions || [])
    }).catch(() => {
      if (mounted) setSessions([])
    })
    return () => {
      mounted = false
    }
  }, [])

  const setField = (field, value) => setForm((prev) => ({ ...prev, [field]: value }))

  const handleSave = async () => {
    setSaving(true)
    await updateHealthProfile({
      ...form,
      age: form.age ? Number(form.age) : null,
      height: form.height ? Number(form.height) : null,
      weight: form.weight ? Number(form.weight) : null,
      restingBPM: form.restingBPM ? Number(form.restingBPM) : null,
      onboardingComplete: true,
    })
    setSaving(false)
  }

  const recentSessions = sessions.slice(0, 5)
  const avgBpm = useMemo(() => {
    const values = sessions.map((session) => session.mean_bpm).filter((value) => typeof value === 'number' && value > 0)
    if (!values.length) return null
    return Math.round(values.reduce((sum, value) => sum + value, 0) / values.length)
  }, [sessions])

  const wellnessTrend = useMemo(() => {
    const values = sessions.map((session) => session.wellness_score ?? (session.session_quality ? session.session_quality * 100 : null)).filter((value) => value != null)
    if (!values.length) return 'No trend yet'
    const latest = values[0]
    const average = values.reduce((sum, value) => sum + value, 0) / values.length
    if (Math.abs(latest - average) <= 5) return 'Stable'
    return latest > average ? 'Improving' : 'Needs attention'
  }, [sessions])

  return (
    <MainLayout>
      <div className="space-y-8 pb-12">
        <motion.section initial={{ opacity: 0, y: -16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
          <div className="flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
            <div>
              <p className="text-sm text-cyan-200">Patient profile</p>
              <h1 className="mt-2 text-3xl font-semibold text-white">Medical history and wellness context</h1>
              <p className="mt-3 max-w-3xl text-sm leading-7 text-slate-400">
                Edit your demographics and health context safely. The saved profile is used for interpretation, history comparison, and reporting.
              </p>
            </div>
            <button
              type="button"
              onClick={handleSave}
              disabled={saving}
              className="inline-flex items-center gap-2 rounded-2xl bg-gradient-to-r from-cyan-400 to-blue-600 px-5 py-3 font-semibold text-slate-950 transition hover:brightness-110 disabled:opacity-60"
            >
              <Save size={18} />
              {saving ? 'Saving…' : 'Save profile'}
            </button>
          </div>
        </motion.section>

        <div className="grid gap-6 lg:grid-cols-[1fr_0.85fr]">
          <motion.section initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
            <div className="flex items-center gap-3">
              <div className="rounded-2xl bg-cyan-400/10 p-3 text-cyan-200">
                <User size={20} />
              </div>
              <div>
                <h2 className="text-xl font-semibold text-white">Demographics and lifestyle</h2>
                <p className="text-sm text-slate-400">Stored against your VitalSense account</p>
              </div>
            </div>

            <div className="mt-6 grid gap-4 sm:grid-cols-2">
              {[
                ['name', 'Full name', 'text'],
                ['age', 'Age', 'number'],
                ['gender', 'Gender', 'text'],
                ['blood_group', 'Blood group', 'text'],
                ['height', 'Height (cm)', 'number'],
                ['weight', 'Weight (kg)', 'number'],
                ['restingBPM', 'Resting BPM', 'number'],
                ['activityLevel', 'Activity level', 'text'],
                ['sleep_quality', 'Sleep quality', 'text'],
                ['exercise_frequency', 'Exercise frequency', 'text'],
                ['stress_level', 'Stress level', 'text'],
                ['emergency_contact', 'Emergency contact', 'text'],
              ].map(([field, label, type]) => (
                <label key={field} className="block">
                  <span className="mb-2 block text-sm text-slate-300">{label}</span>
                  <input
                    type={type}
                    value={form[field] || ''}
                    onChange={(e) => setField(field, e.target.value)}
                    className="w-full rounded-2xl border border-white/10 bg-slate-950/80 px-4 py-3 text-white outline-none transition focus:border-cyan-400/60"
                  />
                </label>
              ))}
            </div>
          </motion.section>

          <motion.section initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
            <div className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
              <div className="flex items-center gap-3">
                <Shield className="text-cyan-300" size={20} />
                <h2 className="text-xl font-semibold text-white">Health summary</h2>
              </div>
              <div className="mt-5 space-y-3 text-sm text-slate-300">
                <SummaryRow label="Email" value={user?.email || 'Not set'} />
                <SummaryRow label="Allergies" value={form.allergies || 'None listed'} />
                <SummaryRow label="Medications" value={form.medications || 'None listed'} />
                <SummaryRow label="Cardiac conditions" value={form.cardiac_conditions || 'None listed'} />
                <SummaryRow label="Respiratory conditions" value={form.respiratory_conditions || 'None listed'} />
                <SummaryRow label="Stress/anxiety history" value={form.stress_anxiety_history || 'None listed'} />
              </div>
            </div>

            <div className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
              <div className="flex items-center gap-3">
                <Heart className="text-rose-300" size={20} />
                <h2 className="text-xl font-semibold text-white">Clinical context</h2>
              </div>
              <div className="mt-5 grid gap-3">
                <Metric label="Sessions completed" value={sessions.length} icon={FileText} />
                <Metric label="Average BPM" value={avgBpm != null ? `${avgBpm} bpm` : '--'} icon={Activity} />
                <Metric label="Wellness trend" value={wellnessTrend} icon={TrendingUp} />
                <Metric label="Member since" value={new Date().getFullYear()} icon={Calendar} />
              </div>
            </div>
          </motion.section>
        </div>

        <motion.section initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
          <div className="flex items-center justify-between">
            <h2 className="text-xl font-semibold text-white">Recent sessions</h2>
            <span className="text-sm text-slate-400">Latest {recentSessions.length}</span>
          </div>
          <div className="mt-5 grid gap-3">
            {recentSessions.map((session) => (
              <div key={session.session_id} className="rounded-2xl border border-white/8 bg-white/5 p-4">
                <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <p className="text-sm font-medium text-white">Session {session.session_id.slice(0, 8)}</p>
                    <p className="mt-1 text-xs text-slate-500">{session.start_time ? new Date(session.start_time).toLocaleString() : 'Unknown date'}</p>
                  </div>
                  <div className="grid grid-cols-2 gap-3 text-sm sm:grid-cols-4 sm:text-right">
                    <span className="text-slate-400">{Math.round(session.mean_bpm || 0)} bpm</span>
                    <span className="text-slate-400">Q {Math.round((session.session_quality || 0) * 100)}%</span>
                    <span className="text-slate-400">W {Math.round(session.wellness_score || 0)}%</span>
                    <span className="text-slate-400">{session.status || 'completed'}</span>
                  </div>
                </div>
              </div>
            ))}
            {!recentSessions.length && <div className="rounded-2xl border border-dashed border-white/10 bg-white/5 p-6 text-sm text-slate-400">No session history yet.</div>}
          </div>
        </motion.section>
      </div>
    </MainLayout>
  )
}

const SummaryRow = ({ label, value }) => (
  <div className="flex items-center justify-between gap-4 rounded-2xl border border-white/8 bg-white/5 px-4 py-3">
    <span className="text-slate-400">{label}</span>
    <span className="text-right text-white">{value}</span>
  </div>
)

const Metric = ({ label, value, icon: Icon }) => (
  <div className="flex items-center justify-between rounded-2xl border border-white/8 bg-white/5 px-4 py-3">
    <div className="flex items-center gap-2 text-slate-400"><Icon size={16} />{label}</div>
    <span className="font-medium text-white">{value}</span>
  </div>
)

export default Profile
