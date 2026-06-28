import { useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { motion } from 'framer-motion'
import { Activity, Shield, Sparkles, ArrowRight } from 'lucide-react'
import { useAuthStore } from '../store/authStore'

const Login = () => {
  const [email, setEmail] = useState('demo@vitalsense.com')
  const [password, setPassword] = useState('demo123')
  const [rememberMe, setRememberMe] = useState(true)
  const { login, loading, error } = useAuthStore()
  const navigate = useNavigate()
  const location = useLocation()

  const handleSubmit = async (e) => {
    e.preventDefault()
    const result = await login(email, password, rememberMe)
    if (result.success) {
      const redirectTo = location.state?.from || '/dashboard'
      navigate(redirectTo, { replace: true })
    }
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 relative overflow-hidden">
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_top,_rgba(20,184,166,0.18),_transparent_36%),radial-gradient(circle_at_bottom_right,_rgba(59,130,246,0.16),_transparent_32%)]" />
      <div className="relative z-10 min-h-screen grid lg:grid-cols-[1.1fr_0.9fr]">
        <section className="hidden lg:flex flex-col justify-between p-12 xl:p-16 border-r border-white/5">
          <div>
            <div className="inline-flex items-center gap-3 px-4 py-2 rounded-full bg-white/5 border border-white/10 text-sm text-cyan-200">
              <Sparkles size={16} />
              Real-time healthcare monitoring platform
            </div>
            <h1 className="mt-8 text-5xl xl:text-6xl font-semibold leading-tight tracking-tight text-white">
              VitalSense keeps physiological monitoring real, stable, and clinically readable.
            </h1>
            <p className="mt-6 max-w-xl text-lg text-slate-300 leading-8">
              Sign in to access live 5-minute sessions, AI interpretation, patient history, and exportable reports backed by real rPPG extraction.
            </p>
          </div>

          <div className="grid grid-cols-3 gap-4 max-w-2xl">
            {[
              ['Live BPM', 'FFT-backed extraction'],
              ['AI Insights', 'Interpretation only'],
              ['Reports', 'PDF clinical summaries'],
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
            className="w-full max-w-lg rounded-[28px] border border-white/10 bg-slate-900/80 backdrop-blur-2xl p-8 sm:p-10 shadow-2xl shadow-cyan-950/20"
          >
            <div className="flex items-center gap-3">
              <div className="h-12 w-12 rounded-2xl bg-gradient-to-br from-cyan-400 to-blue-600 flex items-center justify-center text-slate-950">
                <Activity size={24} />
              </div>
              <div>
                <h2 className="text-2xl font-semibold text-white">Sign in</h2>
                <p className="text-sm text-slate-400">Use your VitalSense patient account</p>
              </div>
            </div>

            {error && <div className="mt-6 rounded-2xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-200">{error}</div>}

            <div className="mt-8 space-y-5">
              <label className="block">
                <span className="mb-2 block text-sm text-slate-300">Email</span>
                <input
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  className="w-full rounded-2xl border border-white/10 bg-slate-950/80 px-4 py-3 text-white outline-none transition focus:border-cyan-400/60"
                  required
                />
              </label>

              <label className="block">
                <span className="mb-2 block text-sm text-slate-300">Password</span>
                <input
                  type="password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="w-full rounded-2xl border border-white/10 bg-slate-950/80 px-4 py-3 text-white outline-none transition focus:border-cyan-400/60"
                  required
                />
              </label>

              <label className="flex items-center gap-3 text-sm text-slate-300">
                <input
                  type="checkbox"
                  checked={rememberMe}
                  onChange={(e) => setRememberMe(e.target.checked)}
                  className="h-4 w-4 rounded border-slate-600 bg-slate-900 text-cyan-500"
                />
                Remember me on this device
              </label>
            </div>

            <button
              type="submit"
              disabled={loading}
              className="mt-8 flex w-full items-center justify-center gap-2 rounded-2xl bg-gradient-to-r from-cyan-400 to-blue-600 px-4 py-3.5 font-semibold text-slate-950 transition hover:brightness-110 disabled:opacity-60"
            >
              {loading ? 'Signing in…' : 'Enter dashboard'}
              {!loading && <ArrowRight size={18} />}
            </button>

            <div className="mt-6 flex items-center justify-between text-sm text-slate-400">
              <Link to="/signup" className="text-cyan-300 hover:text-cyan-200">
                Create an account
              </Link>
              <Link to="/dashboard" className="text-slate-500 hover:text-slate-300">
                Continue as guest
              </Link>
            </div>

            <div className="mt-8 flex items-center gap-3 rounded-2xl border border-emerald-400/20 bg-emerald-400/10 px-4 py-3 text-sm text-emerald-100">
              <Shield size={18} />
              Demo account: demo@vitalsense.com / demo123
            </div>
          </motion.form>
        </section>
      </div>
    </div>
  )
}

export default Login
