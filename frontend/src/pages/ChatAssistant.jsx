import { useEffect, useMemo, useRef, useState } from 'react'
import MainLayout from '../layouts/MainLayout'
import { chatbotAPI, sessionsAPI } from '../services/api'
import useSessionStore from '../stores/sessionStore'
import { MessageCircle, Send, Loader2, Sparkles } from 'lucide-react'

const renderMarkdown = (text) => {
  if (!text) return ''
  return text
    .replace(/```([\s\S]*?)```/g, '<pre class="whitespace-pre-wrap rounded-2xl bg-slate-950/80 p-4 text-sm text-slate-200">$1</pre>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\n/g, '<br/>')
}

const ChatAssistant = () => {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [bootstrapping, setBootstrapping] = useState(true)
  const endRef = useRef(null)
  const currentSession = useSessionStore((s) => s.currentSession)
  const sessionId = currentSession?.id
  const [latestSessionId, setLatestSessionId] = useState(null)

  const intro = useMemo(() => ({
    role: 'assistant',
    text: 'I answer using your persisted VitalSense data only. Ask about confidence, HRV, stress, recovery, or compare sessions.',
  }), [])

  useEffect(() => {
    let mounted = true
    const load = async () => {
      try {
        const [history, latestSessions] = await Promise.all([
          chatbotAPI.getHistory().catch(() => ({ messages: [] })),
          sessionsAPI.getSessions({ limit: 5 }).catch(() => ({ sessions: [] })),
        ])
        const hasHistory = history?.messages?.length
        const seeded = hasHistory
          ? history.messages.map((message) => ({ role: message.role, text: message.content, session_id: message.session_id }))
          : [intro]
        // Pick the most recent completed session (end_time present and duration >= configured limit)
        const sessions = latestSessions?.sessions || []
        const findCompleted = (arr) => {
          for (const s of arr) {
            if (s.end_time) {
              const start = new Date(s.start_time)
              const end = new Date(s.end_time)
              const duration = (end - start) / 1000
              const limit = s.duration_limit_sec || 300
              if (duration >= limit || s.status === 'completed') return s
            }
          }
          return null
        }

        const latest = findCompleted(sessions) || sessions[0]
        if (latest && !hasHistory) {
          seeded.push({
            role: 'assistant',
            text: `Latest session ${latest.session_id.slice(0, 8)} shows ${Math.round(latest.mean_bpm || 0)} bpm with ${Math.round((latest.session_quality || 0) * 100)}% quality. Ask me to compare it with prior sessions.`,
          })
          if (latest && latest.session_id) setLatestSessionId(latest.session_id)
        }
        if (mounted) setMessages(seeded)
      } finally {
        if (mounted) setBootstrapping(false)
      }
    }
    load()
    return () => {
      mounted = false
    }
  }, [intro])

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  const send = async () => {
    const question = input.trim()
    if (!question || loading) return

    setInput('')
    setMessages((current) => [...current, { role: 'user', text: question }])
    setLoading(true)

    try {
      // prefer active current session; fallback to latest persisted session
      const sid = sessionId || latestSessionId
      const response = await chatbotAPI.ask(question, sid)
      setMessages((current) => [
        ...current,
        {
          role: 'assistant',
          text: response.answer || 'No response available.',
          engine: response.engine,
        },
      ])
    } catch (error) {
      setMessages((current) => [
        ...current,
        {
          role: 'assistant',
          text: error?.detail || error?.message || 'Assistant unavailable. Try again.',
        },
      ])
    } finally {
      setLoading(false)
    }
  }

  return (
    <MainLayout>
      <div className="mx-auto flex max-w-4xl flex-col gap-6 pb-12">
        <section className="rounded-[28px] border border-white/10 bg-slate-900/70 p-8 backdrop-blur-xl">
          <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
            <div>
              <p className="text-sm text-cyan-200">Health assistant</p>
              <h1 className="mt-2 text-3xl font-semibold text-white">Ask about your real session data</h1>
              <p className="mt-3 max-w-3xl text-sm leading-7 text-slate-400">
                The assistant uses Gemini plus your persisted sessions, medical history, and conversation log to explain the numbers without inventing them.
              </p>
            </div>
            <div className="inline-flex items-center gap-2 rounded-full border border-emerald-400/20 bg-emerald-400/10 px-4 py-2 text-sm text-emerald-100">
              <Sparkles size={15} />
              Persistent chat history enabled
            </div>
          </div>
        </section>

        <section className="rounded-[28px] border border-white/10 bg-slate-900/70 p-4 backdrop-blur-xl">
          {sessionId || latestSessionId ? (
            <div className="mb-3 px-2">
              <div className="inline-flex items-center gap-2 rounded-full border border-white/6 bg-white/5 px-3 py-1 text-xs text-slate-200">
                <MessageCircle size={14} />
                {sessionId ? `Using live session ${sessionId.slice(0,8)}` : `Using latest session ${latestSessionId.slice(0,8)}`}
              </div>
            </div>
          ) : null}

          <div className="max-h-[60vh] space-y-4 overflow-y-auto px-2 py-2">
            {(bootstrapping ? [intro] : messages).map((message, index) => (
              <div
                key={`${message.role}-${index}`}
                className={`max-w-[92%] rounded-3xl px-5 py-4 text-sm leading-7 ${message.role === 'user' ? 'ml-auto border border-cyan-400/25 bg-cyan-400/10 text-cyan-50' : 'border border-white/10 bg-white/5 text-slate-200'}`}
              >
                <div dangerouslySetInnerHTML={{ __html: renderMarkdown(message.text) }} />
                {message.engine && <p className="mt-2 text-[11px] uppercase tracking-wide text-slate-500">{message.engine}</p>}
              </div>
            ))}
            {loading && (
              <div className="flex items-center gap-3 rounded-3xl border border-white/10 bg-white/5 px-5 py-4 text-sm text-slate-400">
                <Loader2 className="animate-spin" size={16} />
                Thinking about your session data…
              </div>
            )}
            <div ref={endRef} />
          </div>
        </section>

        <section className="flex gap-3 rounded-[28px] border border-white/10 bg-slate-900/70 p-4 backdrop-blur-xl">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                send()
              }
            }}
            placeholder="Why was my confidence low during the last session?"
            rows="2"
            className="flex-1 resize-none rounded-2xl border border-white/10 bg-slate-950/80 px-4 py-3 text-white outline-none transition focus:border-cyan-400/60"
          />
          <button
            type="button"
            onClick={send}
            disabled={loading || !input.trim()}
            className="inline-flex min-h-[56px] min-w-[56px] items-center justify-center rounded-2xl bg-gradient-to-r from-cyan-400 to-blue-600 text-slate-950 transition hover:brightness-110 disabled:opacity-60"
          >
            <Send size={18} />
          </button>
        </section>
      </div>
    </MainLayout>
  )
}

export default ChatAssistant
