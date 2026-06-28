import { Link } from 'react-router-dom'
import { motion } from 'framer-motion'
import { Activity, Brain, Shield, Sparkles, ArrowRight, ClipboardList, FileText } from 'lucide-react'

const featureCards = [
  {
    icon: Activity,
    title: 'Real-time physiology',
    desc: 'rPPG, BPM, FFT, HRV, respiratory rate, stress, and perfusion all originate from extracted signals.',
  },
  {
    icon: Brain,
    title: 'AI interpretation layer',
    desc: 'Gemini explains trends, confidence, anomalies, and recovery without inventing vitals.',
  },
  {
    icon: Shield,
    title: 'Persistent healthcare data',
    desc: 'Medical intake, sessions, chatbot history, and PDFs are stored in PostgreSQL.',
  },
]

const Landing = () => {
  const continueGuest = () => {
    localStorage.setItem('vitalsense_guest', '1')
    window.location.href = '/dashboard'
  }

  return (
    <div className="min-h-screen bg-slate-950 text-white overflow-hidden relative">
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_top_left,_rgba(14,165,233,0.16),_transparent_30%),radial-gradient(circle_at_bottom_right,_rgba(16,185,129,0.12),_transparent_34%),linear-gradient(180deg,_rgba(2,6,23,0.2),_rgba(2,6,23,0.92))]" />
      <header className="relative z-10 mx-auto flex max-w-7xl items-center justify-between px-6 py-6 lg:px-8">
        <div className="flex items-center gap-3">
          <div className="h-11 w-11 rounded-2xl bg-gradient-to-br from-cyan-400 to-blue-600 flex items-center justify-center text-slate-950">
            <Activity size={22} />
          </div>
          <div>
            <p className="text-lg font-semibold tracking-wide">VitalSense</p>
            <p className="text-xs text-slate-400">AI Healthcare Monitoring Platform</p>
          </div>
        </div>
        <div className="flex items-center gap-3">
          <Link to="/login" className="rounded-2xl px-4 py-2 text-sm text-slate-300 transition hover:text-white">
            Login
          </Link>
          <Link
            to="/signup"
            className="rounded-2xl bg-white/10 px-4 py-2 text-sm font-medium text-white backdrop-blur transition hover:bg-white/15"
          >
            Get started
          </Link>
        </div>
      </header>

      <main className="relative z-10 mx-auto grid max-w-7xl gap-16 px-6 pb-20 pt-8 lg:grid-cols-[1.05fr_0.95fr] lg:px-8 lg:pt-14">
        <section className="max-w-3xl">
          <motion.div
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            className="inline-flex items-center gap-2 rounded-full border border-cyan-400/20 bg-cyan-400/10 px-4 py-2 text-sm text-cyan-100"
          >
            <Sparkles size={15} />
            Real-time, scientific, patient-safe monitoring
          </motion.div>

          <motion.h1
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.08 }}
            className="mt-8 text-5xl font-semibold leading-tight tracking-tight text-white md:text-6xl"
          >
            A complete AI healthcare platform built around real physiological extraction.
          </motion.h1>

          <motion.p
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.14 }}
            className="mt-6 max-w-2xl text-lg leading-8 text-slate-300"
          >
            VitalSense keeps the monitoring core untouched while adding secure auth, medical intake, session history, AI insights, analytics, and printable clinical reports.
          </motion.p>

          <motion.div
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.2 }}
            className="mt-10 flex flex-wrap gap-4"
          >
            <Link
              to="/signup"
              className="inline-flex items-center gap-2 rounded-2xl bg-gradient-to-r from-cyan-400 to-blue-600 px-6 py-3.5 font-semibold text-slate-950 transition hover:brightness-110"
            >
              Create account
              <ArrowRight size={18} />
            </Link>
            <button
              type="button"
              onClick={continueGuest}
              className="inline-flex items-center gap-2 rounded-2xl border border-white/10 bg-white/5 px-6 py-3.5 font-semibold text-white transition hover:bg-white/10"
            >
              Continue as guest
            </button>
          </motion.div>

          <div className="mt-12 grid gap-4 sm:grid-cols-3">
            {[
              ['5-minute sessions', 'Countdown phases, freeze-at-end session handling'],
              ['Medical intake', 'Demographics, history, medications, lifestyle'],
              ['Clinical exports', 'PDF reports and persistent history'],
            ].map(([title, desc]) => (
              <div key={title} className="rounded-2xl border border-white/8 bg-white/5 p-4 backdrop-blur-xl">
                <p className="text-sm font-medium text-white">{title}</p>
                <p className="mt-1 text-xs leading-5 text-slate-400">{desc}</p>
              </div>
            ))}
          </div>
        </section>

        <section className="grid gap-5">
          <div className="rounded-[30px] border border-white/10 bg-slate-900/75 p-6 shadow-2xl shadow-cyan-950/20 backdrop-blur-xl">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-slate-400">Workflow</p>
                <h2 className="text-2xl font-semibold text-white">From onboarding to reports</h2>
              </div>
              <ClipboardList className="text-cyan-300" />
            </div>
            <div className="mt-6 space-y-4">
              {[
                'Sign up with your medical intake',
                'Start a 5-minute live monitoring session',
                'Review AI insights and historical analytics',
                'Download a professional PDF report',
              ].map((step, index) => (
                <div key={step} className="flex items-start gap-4 rounded-2xl border border-white/8 bg-white/5 p-4">
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-cyan-400/15 text-sm font-semibold text-cyan-100">
                    {index + 1}
                  </div>
                  <p className="text-sm leading-6 text-slate-200">{step}</p>
                </div>
              ))}
            </div>
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            {featureCards.map(({ icon: Icon, title, desc }) => (
              <div key={title} className="rounded-[28px] border border-white/10 bg-slate-900/70 p-5 backdrop-blur-xl">
                <div className="inline-flex h-11 w-11 items-center justify-center rounded-2xl bg-gradient-to-br from-cyan-400/20 to-blue-500/20 text-cyan-200">
                  <Icon size={20} />
                </div>
                <h3 className="mt-4 text-base font-semibold text-white">{title}</h3>
                <p className="mt-2 text-sm leading-6 text-slate-400">{desc}</p>
              </div>
            ))}
          </div>

          <div className="rounded-[28px] border border-emerald-400/15 bg-emerald-400/10 p-5 backdrop-blur-xl">
            <p className="text-sm font-medium text-emerald-100">Clinical rule</p>
            <p className="mt-2 text-sm leading-6 text-emerald-50/90">
              AI only interprets extracted signals. It does not fabricate BPM, HRV, respiration, or stress values.
            </p>
          </div>
        </section>
      </main>
    </div>
  )
}

export default Landing
