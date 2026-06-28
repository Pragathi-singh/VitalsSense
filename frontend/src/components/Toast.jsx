import { useEffect } from 'react'
import { X, CheckCircle, AlertCircle, Info } from 'lucide-react'
import useToastStore from '../stores/toastStore'

const icons = { success: CheckCircle, error: AlertCircle, info: Info }

const Toast = () => {
  const { toasts, remove } = useToastStore()

  return (
    <div className="fixed bottom-6 right-6 z-[100] flex flex-col gap-2 max-w-sm">
      {toasts.map((t) => {
        const Icon = icons[t.type] || Info
        return (
          <div
            key={t.id}
            className={`flex items-start gap-3 px-4 py-3 rounded-xl border shadow-lg backdrop-blur-md animate-in ${
              t.type === 'error'
                ? 'bg-red-950/90 border-red-500/40 text-red-100'
                : t.type === 'success'
                  ? 'bg-emerald-950/90 border-emerald-500/40 text-emerald-100'
                  : 'bg-slate-900/95 border-cyan-500/30 text-slate-100'
            }`}
          >
            <Icon className="w-5 h-5 shrink-0 mt-0.5" />
            <p className="text-sm flex-1">{t.message}</p>
            <button type="button" onClick={() => remove(t.id)} className="opacity-60 hover:opacity-100">
              <X size={16} />
            </button>
          </div>
        )
      })}
    </div>
  )
}

export const toast = {
  success: (msg) => useToastStore.getState().push(msg, 'success'),
  error: (msg) => useToastStore.getState().push(msg, 'error'),
  info: (msg) => useToastStore.getState().push(msg, 'info'),
}

export default Toast
