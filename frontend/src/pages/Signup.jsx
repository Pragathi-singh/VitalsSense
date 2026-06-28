import { useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { motion } from 'framer-motion'
import { ClipboardList, Sparkles, ArrowRight } from 'lucide-react'
import { useAuthStore } from '../store/authStore'

const initialForm = {
  name: '',
  email: '',
  password: '',
  rememberMe: true,
  age: '',
  gender: '',
  height: '',
  weight: '',
  blood_group: '',
  allergies: '',
  medical_history: '',
  medications: '',
  smoking_status: '',
  alcohol_consumption: '',
  sleep_quality: '',
  exercise_frequency: '',
  stress_level: '',
  emergency_contact: '',
  cardiac_conditions: '',
  respiratory_conditions: '',
  stress_anxiety_history: '',
  restingBPM: '',
  activityLevel: '',
}

const Input = ({ label, ...props }) => (
  <label className="block">
    <span className="mb-2 block text-sm text-slate-300">{label}</span>
    <input
      {...props}
      className="w-full rounded-2xl border border-white/10 bg-slate-950/80 px-4 py-3 text-white outline-none transition focus:border-cyan-400/60"
    />
  </label>
)

const Select = ({ label, children, ...props }) => (
  <label className="block">
    <span className="mb-2 block text-sm text-slate-300">{label}</span>
    <select
      {...props}
      className="w-full rounded-2xl border border-white/10 bg-slate-950/80 px-4 py-3 text-white outline-none transition focus:border-cyan-400/60"
    >
      {children}
    </select>
  </label>
)

const Textarea = ({ label, ...props }) => (
  <label className="block">
    <span className="mb-2 block text-sm text-slate-300">{label}</span>
    <textarea
      {...props}
      className="w-full rounded-2xl border border-white/10 bg-slate-950/80 px-4 py-3 text-white outline-none transition focus:border-cyan-400/60"
    />
  </label>
)

const Signup = () => {
  const [form, setForm] = useState(initialForm)
  const { signup, loading, error } = useAuthStore()
  const navigate = useNavigate()

  const intakeSummary = useMemo(
    () => [
      'name',
      'age',
      'gender',
      'height',
      'weight',
      'blood_group',
      'medical_history',
      'medications',
    ].filter((key) => Boolean(form[key] && String(form[key]).trim())),
    [form],
  )

  const setField = (field, value) => {
    setForm((prev) => ({ ...prev, [field]: value }))
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    const result = await signup({
      ...form,
      age: form.age ? Number(form.age) : null,
      height: form.height ? Number(form.height) : null,
      weight: form.weight ? Number(form.weight) : null,
      resting_bpm: form.restingBPM ? Number(form.restingBPM) : null,
      rememberMe: form.rememberMe,
      onboardingComplete: true,
    })

    if (result.success) {
      navigate('/dashboard', { replace: true })
    }
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 relative overflow-hidden">
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_top_left,_rgba(14,165,233,0.18),_transparent_33%),radial-gradient(circle_at_bottom_right,_rgba(16,185,129,0.14),_transparent_34%)]" />
      <div className="relative z-10 grid min-h-screen lg:grid-cols-[0.95fr_1.05fr]">
        <section className="hidden lg:flex flex-col justify-between p-12 xl:p-16 border-r border-white/5">
          <div>
            <div className="inline-flex items-center gap-3 rounded-full border border-white/10 bg-white/5 px-4 py-2 text-sm text-cyan-200">
              <Sparkles size={16} />
              Medical intake and secure patient onboarding
            </div>
            <h1 className="mt-8 text-5xl xl:text-6xl font-semibold leading-tight tracking-tight text-white">
              Create a patient profile that powers real-time, clinically readable monitoring.
            </h1>
            <p className="mt-6 max-w-xl text-lg text-slate-300 leading-8">
              VitalSense stores demographics, history, and lifestyle context in PostgreSQL so every session can be interpreted against a real medical baseline.
            </p>
          </div>

          <div className="grid grid-cols-2 gap-4 max-w-2xl">
            {[
              ['JWT auth', 'Persistent sessions and refresh tokens'],
              ['Medical intake', 'Clinical profile stored securely'],
              ['Real vitals', 'No fabricated BPM or stress values'],
              ['AI reasoning', 'Gemini only interprets extracted metrics'],
            ].map(([title, subtitle]) => (
              <div key={title} className="rounded-2xl border border-white/10 bg-white/5 p-4 backdrop-blur-xl">
                <p className="text-sm text-slate-300">{title}</p>
                <p className="mt-1 text-xs text-slate-500">{subtitle}</p>
              </div>
            ))}
          </div>
        </section>

        <section className="flex items-center justify-center p-4 sm:p-8 lg:p-12">
          <motion.form
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            onSubmit={handleSubmit}
            className="w-full max-w-3xl rounded-[28px] border border-white/10 bg-slate-900/80 backdrop-blur-2xl p-8 sm:p-10 shadow-2xl shadow-cyan-950/20"
          >
            <div className="flex items-center gap-3">
              <div className="h-12 w-12 rounded-2xl bg-gradient-to-br from-emerald-400 to-cyan-500 flex items-center justify-center text-slate-950">
                <ClipboardList size={24} />
              </div>
              <div>
                <h2 className="text-2xl font-semibold text-white">Create patient account</h2>
                <p className="text-sm text-slate-400">Identity, authentication, and intake in one flow</p>
              </div>
            </div>

            {error && <div className="mt-6 rounded-2xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-200">{error}</div>}

            <div className="mt-8 grid gap-5 md:grid-cols-2">
              <Input label="Full name" value={form.name} onChange={(e) => setField('name', e.target.value)} required />
              <Input label="Email" type="email" value={form.email} onChange={(e) => setField('email', e.target.value)} required />
              <Input label="Password" type="password" value={form.password} onChange={(e) => setField('password', e.target.value)} required />
              <Input label="Emergency contact" value={form.emergency_contact} onChange={(e) => setField('emergency_contact', e.target.value)} />

              <Input label="Age" type="number" value={form.age} onChange={(e) => setField('age', e.target.value)} />
              <Select label="Gender" value={form.gender} onChange={(e) => setField('gender', e.target.value)}>
                <option value="">Select…</option>
                <option value="Male">Male</option>
                <option value="Female">Female</option>
                <option value="Other">Other</option>
                <option value="Prefer not to say">Prefer not to say</option>
              </Select>
              <Input label="Height (cm)" type="number" value={form.height} onChange={(e) => setField('height', e.target.value)} />
              <Input label="Weight (kg)" type="number" value={form.weight} onChange={(e) => setField('weight', e.target.value)} />

              <Select label="Blood group" value={form.blood_group} onChange={(e) => setField('blood_group', e.target.value)}>
                <option value="">Select…</option>
                <option value="A+">A+</option>
                <option value="A-">A-</option>
                <option value="B+">B+</option>
                <option value="B-">B-</option>
                <option value="AB+">AB+</option>
                <option value="AB-">AB-</option>
                <option value="O+">O+</option>
                <option value="O-">O-</option>
              </Select>
              <Input label="Resting BPM" type="number" value={form.restingBPM} onChange={(e) => setField('restingBPM', e.target.value)} />

              <Select label="Smoking status" value={form.smoking_status} onChange={(e) => setField('smoking_status', e.target.value)}>
                <option value="">Select…</option>
                <option value="Never">Never</option>
                <option value="Former">Former</option>
                <option value="Current">Current</option>
              </Select>
              <Select label="Alcohol consumption" value={form.alcohol_consumption} onChange={(e) => setField('alcohol_consumption', e.target.value)}>
                <option value="">Select…</option>
                <option value="Never">Never</option>
                <option value="Rarely">Rarely</option>
                <option value="Occasionally">Occasionally</option>
                <option value="Regularly">Regularly</option>
              </Select>

              <Select label="Sleep quality" value={form.sleep_quality} onChange={(e) => setField('sleep_quality', e.target.value)}>
                <option value="">Select…</option>
                <option value="Poor">Poor</option>
                <option value="Fair">Fair</option>
                <option value="Good">Good</option>
                <option value="Excellent">Excellent</option>
              </Select>
              <Select label="Exercise frequency" value={form.exercise_frequency} onChange={(e) => setField('exercise_frequency', e.target.value)}>
                <option value="">Select…</option>
                <option value="Never">Never</option>
                <option value="1-2 times/week">1-2 times/week</option>
                <option value="3-4 times/week">3-4 times/week</option>
                <option value="5+ times/week">5+ times/week</option>
              </Select>

              <Select label="Stress level" value={form.stress_level} onChange={(e) => setField('stress_level', e.target.value)}>
                <option value="">Select…</option>
                <option value="Low">Low</option>
                <option value="Moderate">Moderate</option>
                <option value="High">High</option>
                <option value="Very High">Very High</option>
              </Select>
              <Select label="Activity level" value={form.activityLevel} onChange={(e) => setField('activityLevel', e.target.value)}>
                <option value="">Select…</option>
                <option value="Sedentary">Sedentary</option>
                <option value="Lightly Active">Lightly Active</option>
                <option value="Moderately Active">Moderately Active</option>
                <option value="Very Active">Very Active</option>
              </Select>

              <div className="md:col-span-2 grid gap-5 md:grid-cols-2">
                <Textarea label="Allergies" rows="3" value={form.allergies} onChange={(e) => setField('allergies', e.target.value)} />
                <Textarea label="Medical history" rows="3" value={form.medical_history} onChange={(e) => setField('medical_history', e.target.value)} />
                <Textarea label="Medications" rows="3" value={form.medications} onChange={(e) => setField('medications', e.target.value)} />
                <Textarea label="Cardiac conditions" rows="3" value={form.cardiac_conditions} onChange={(e) => setField('cardiac_conditions', e.target.value)} />
                <Textarea label="Respiratory conditions" rows="3" value={form.respiratory_conditions} onChange={(e) => setField('respiratory_conditions', e.target.value)} />
                <Textarea label="Stress or anxiety history" rows="3" value={form.stress_anxiety_history} onChange={(e) => setField('stress_anxiety_history', e.target.value)} />
              </div>
            </div>

            <div className="mt-6 flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
              <label className="flex items-center gap-3 text-sm text-slate-300">
                <input
                  type="checkbox"
                  checked={form.rememberMe}
                  onChange={(e) => setField('rememberMe', e.target.checked)}
                  className="h-4 w-4 rounded border-slate-600 bg-slate-900 text-cyan-500"
                />
                Remember this device
              </label>

              <div className="text-sm text-slate-500">
                {intakeSummary.length} intake fields completed
              </div>
            </div>

            <button
              type="submit"
              disabled={loading}
              className="mt-8 flex w-full items-center justify-center gap-2 rounded-2xl bg-gradient-to-r from-emerald-400 to-cyan-500 px-4 py-3.5 font-semibold text-slate-950 transition hover:brightness-110 disabled:opacity-60"
            >
              {loading ? 'Creating account…' : 'Create account and continue'}
              {!loading && <ArrowRight size={18} />}
            </button>

            <div className="mt-6 text-center text-sm text-slate-400">
              Already have an account? <Link to="/login" className="text-cyan-300 hover:text-cyan-200">Sign in</Link>
            </div>
          </motion.form>
        </section>
      </div>
    </div>
  )
}

export default Signup
