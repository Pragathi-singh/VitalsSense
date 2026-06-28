import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { motion } from 'framer-motion'
import { ShieldCheck, Save, ArrowRight, Activity } from 'lucide-react'
import { useAuthStore } from '../store/authStore'

const fieldGroups = [
  {
    title: 'Demographics',
    fields: [
      ['name', 'Full name', 'text'],
      ['age', 'Age', 'number'],
      ['gender', 'Gender', 'select'],
      ['height', 'Height (cm)', 'number'],
      ['weight', 'Weight (kg)', 'number'],
      ['blood_group', 'Blood group', 'text'],
      ['emergency_contact', 'Emergency contact', 'text'],
    ],
  },
  {
    title: 'Lifestyle',
    fields: [
      ['smoking_status', 'Smoking status', 'text'],
      ['alcohol_consumption', 'Alcohol consumption', 'text'],
      ['sleep_quality', 'Sleep quality', 'text'],
      ['exercise_frequency', 'Exercise frequency', 'text'],
      ['stress_level', 'Stress level', 'text'],
      ['activityLevel', 'Activity level', 'select'],
      ['restingBPM', 'Resting BPM', 'number'],
    ],
  },
]

const options = {
  gender: ['Male', 'Female', 'Other', 'Prefer not to say'],
  activityLevel: ['Sedentary', 'Lightly Active', 'Moderately Active', 'Very Active'],
}

const Onboarding = () => {
  const navigate = useNavigate()
  const { healthProfile, updateHealthProfile, loading } = useAuthStore()
  const [form, setForm] = useState(healthProfile || {})

  useEffect(() => {
    setForm(healthProfile || {})
  }, [healthProfile])

  const setField = (field, value) => setForm((prev) => ({ ...prev, [field]: value }))

  const handleSave = async () => {
    const result = await updateHealthProfile({
      ...form,
      age: form.age ? Number(form.age) : null,
      height: form.height ? Number(form.height) : null,
      weight: form.weight ? Number(form.weight) : null,
      restingBPM: form.restingBPM ? Number(form.restingBPM) : null,
      onboardingComplete: true,
    })

    if (result.success) {
      navigate('/dashboard')
    }
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 px-4 py-10">
      <div className="mx-auto max-w-6xl space-y-8">
        <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
          <div className="flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
            <div>
              <div className="inline-flex items-center gap-2 rounded-full border border-cyan-400/20 bg-cyan-400/10 px-4 py-2 text-sm text-cyan-100">
                <ShieldCheck size={16} />
                Medical intake review
              </div>
              <h1 className="mt-5 text-3xl font-semibold text-white">Complete your patient profile</h1>
              <p className="mt-3 max-w-3xl text-sm leading-7 text-slate-400">
                These details are stored in PostgreSQL and used to contextualize future sessions. Editing here does not alter the monitoring core.
              </p>
            </div>
            <button
              type="button"
              onClick={() => navigate('/dashboard')}
              className="inline-flex items-center gap-2 rounded-2xl border border-white/10 bg-white/5 px-5 py-3 text-sm font-medium text-white transition hover:bg-white/10"
            >
              Skip for now
              <ArrowRight size={16} />
            </button>
          </div>
        </motion.div>

        <div className="grid gap-6 lg:grid-cols-2">
          {fieldGroups.map((group) => (
            <motion.section key={group.title} initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
              <h2 className="text-xl font-semibold text-white">{group.title}</h2>
              <div className="mt-6 grid gap-4 sm:grid-cols-2">
                {group.fields.map(([field, label, type]) => (
                  <label key={field} className={field === 'name' ? 'sm:col-span-2 block' : 'block'}>
                    <span className="mb-2 block text-sm text-slate-300">{label}</span>
                    {type === 'select' ? (
                      <select
                        value={form[field] || ''}
                        onChange={(e) => setField(field, e.target.value)}
                        className="w-full rounded-2xl border border-white/10 bg-slate-950/80 px-4 py-3 text-white outline-none transition focus:border-cyan-400/60"
                      >
                        <option value="">Select…</option>
                        {(options[field] || []).map((option) => (
                          <option key={option} value={option}>{option}</option>
                        ))}
                      </select>
                    ) : (
                      <input
                        type={type}
                        value={form[field] || ''}
                        onChange={(e) => setField(field, e.target.value)}
                        className="w-full rounded-2xl border border-white/10 bg-slate-950/80 px-4 py-3 text-white outline-none transition focus:border-cyan-400/60"
                      />
                    )}
                  </label>
                ))}
              </div>
            </motion.section>
          ))}

          <motion.section initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl lg:col-span-2">
            <h2 className="text-xl font-semibold text-white">Medical history</h2>
            <div className="mt-6 grid gap-4 lg:grid-cols-2">
              {[
                ['allergies', 'Allergies'],
                ['medical_history', 'Medical history'],
                ['medications', 'Medications'],
                ['cardiac_conditions', 'Cardiac conditions'],
                ['respiratory_conditions', 'Respiratory conditions'],
                ['stress_anxiety_history', 'Stress or anxiety history'],
              ].map(([field, label]) => (
                <label key={field} className="block">
                  <span className="mb-2 block text-sm text-slate-300">{label}</span>
                  <textarea
                    rows="3"
                    value={form[field] || ''}
                    onChange={(e) => setField(field, e.target.value)}
                    className="w-full rounded-2xl border border-white/10 bg-slate-950/80 px-4 py-3 text-white outline-none transition focus:border-cyan-400/60"
                  />
                </label>
              ))}
            </div>
          </motion.section>
        </div>

        <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
          <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <p className="text-sm text-slate-400">Ready to continue</p>
              <p className="mt-1 text-white">Your profile will be available across dashboard, insights, and reports.</p>
            </div>
            <button
              type="button"
              onClick={handleSave}
              disabled={loading}
              className="inline-flex items-center gap-2 rounded-2xl bg-gradient-to-r from-cyan-400 to-blue-600 px-6 py-3.5 font-semibold text-slate-950 transition hover:brightness-110 disabled:opacity-60"
            >
              <Save size={18} />
              {loading ? 'Saving…' : 'Save profile'}
            </button>
          </div>
        </motion.div>
      </div>
    </div>
  )
}

export default Onboarding
