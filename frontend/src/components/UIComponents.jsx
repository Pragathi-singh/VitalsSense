import React from 'react'
import { motion } from 'framer-motion'
import { TrendingUp, TrendingDown } from 'lucide-react'

/**
 * Stat Card - Shows key metric with trending indicator
 */
export const StatCard = ({ icon: Icon, label, value, unit, trend, trendValue, color = 'cyan', onClick }) => {
  const colorMap = {
    cyan: 'from-neon-cyan to-neon-blue',
    blue: 'from-neon-blue to-neon-purple',
    purple: 'from-neon-purple to-pink-500',
    green: 'from-emerald-400 to-emerald-600',
    red: 'from-red-400 to-red-600',
  }

  const bgColor = colorMap[color] || colorMap.cyan

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3 }}
      whileHover={{ scale: 1.02 }}
      onClick={onClick}
      className="group card-hover cursor-pointer"
    >
      <div className="flex items-start justify-between mb-4">
        <motion.div
          whileHover={{ rotate: 10, scale: 1.1 }}
          className={`p-3 rounded-lg bg-gradient-to-br ${bgColor} text-slate-950`}
        >
          <Icon size={24} />
        </motion.div>
        {trend && (
          <div className={`flex items-center gap-1 text-sm font-semibold ${trend === 'up' ? 'text-emerald-400' : 'text-red-400'}`}>
            {trend === 'up' ? <TrendingUp size={16} /> : <TrendingDown size={16} />}
            {trendValue}%
          </div>
        )}
      </div>

      <p className="text-slate-400 text-sm mb-2">{label}</p>

      <div className="flex items-baseline gap-2">
        <p className="text-3xl font-display font-bold text-slate-100">{value}</p>
        {unit && <p className="text-slate-500 text-sm">{unit}</p>}
      </div>
    </motion.div>
  )
}

/**
 * Metric Card - Large card for important metrics
 */
export const MetricCard = ({ title, value, unit, description, icon: Icon, color = 'cyan', children }) => {
  const colorMap = {
    cyan: 'neon-glow-cyan from-neon-cyan to-neon-blue',
    blue: 'neon-glow-blue from-neon-blue to-neon-purple',
    purple: 'neon-glow-purple from-neon-purple to-pink-500',
  }

  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.95 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: 0.4 }}
      className={`card ${colorMap[color]} relative overflow-hidden`}
    >
      {/* Background glow */}
      <div className="absolute -top-20 -right-20 w-40 h-40 bg-gradient-to-br from-neon-cyan to-transparent opacity-10 rounded-full blur-3xl" />

      <div className="relative z-10">
        <div className="flex items-start justify-between mb-6">
          <div>
            <p className="text-slate-400 text-sm mb-2">{title}</p>
            <div className="flex items-baseline gap-2">
              {(() => {
                const isLongString = typeof value === 'string' && value.length > 12
                const valueClass = isLongString
                  ? 'text-2xl sm:text-3xl md:text-4xl lg:text-4xl font-display font-bold text-slate-100 break-words leading-tight whitespace-normal'
                  : 'text-5xl font-display font-bold text-slate-100'
                return <p className={valueClass} style={isLongString ? { lineHeight: 1.02 } : {}}>{value}</p>
              })()}
              {unit && <p className="text-slate-300 text-lg">{unit}</p>}
            </div>
          </div>
          {Icon && (
            <motion.div
              animate={{ rotate: [0, 10, -10, 0] }}
              transition={{ duration: 4, repeat: Infinity }}
            >
              <Icon size={32} className="text-neon-cyan" />
            </motion.div>
          )}
        </div>

        {description && <p className="text-slate-400 text-sm mb-4">{description}</p>}

        {children}
      </div>
    </motion.div>
  )
}

/**
 * Alert Card - For warnings and system status
 */
export const AlertCard = ({ type = 'info', title, message, icon: Icon, action }) => {
  const typeStyles = {
    info: 'bg-blue-500 bg-opacity-10 border-blue-500 border-opacity-30 text-blue-200',
    warning: 'bg-amber-500 bg-opacity-10 border-amber-500 border-opacity-30 text-amber-200',
    danger: 'bg-red-500 bg-opacity-10 border-red-500 border-opacity-30 text-red-200',
    success: 'bg-emerald-500 bg-opacity-10 border-emerald-500 border-opacity-30 text-emerald-200',
  }

  const iconColorMap = {
    info: 'text-blue-400',
    warning: 'text-amber-400',
    danger: 'text-red-400',
    success: 'text-emerald-400',
  }

  return (
    <motion.div
      initial={{ opacity: 0, x: -20 }}
      animate={{ opacity: 1, x: 0 }}
      className={`p-4 rounded-lg border ${typeStyles[type]}`}
    >
      <div className="flex items-start gap-3">
        {Icon && <Icon size={20} className={`mt-0.5 flex-shrink-0 ${iconColorMap[type]}`} />}
        <div className="flex-1">
          {title && <p className="font-semibold text-sm mb-1">{title}</p>}
          <p className="text-sm opacity-90">{message}</p>
        </div>
        {action && (
          <button className="text-sm font-semibold hover:underline whitespace-nowrap ml-4">
            {action.label}
          </button>
        )}
      </div>
    </motion.div>
  )
}

/**
 * Chart Card - Wrapper for charts
 */
export const ChartCard = ({ title, subtitle, children, loading = false }) => {
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4 }}
      className="card min-h-96"
    >
      <div className="mb-6">
        <h3 className="text-lg font-semibold text-slate-100">{title}</h3>
        {subtitle && <p className="text-sm text-slate-500 mt-1">{subtitle}</p>}
      </div>

      {loading ? (
        <div className="h-80 flex items-center justify-center">
          <div className="animate-spin rounded-full h-12 w-12 border-t-2 border-neon-cyan border-opacity-50" />
        </div>
      ) : (
        <div className="h-80 -mx-6 px-6">{children}</div>
      )}
    </motion.div>
  )
}

/**
 * Status Badge - Small status indicator
 */
export const StatusBadge = ({ status = 'online', label }) => {
  const statusColors = {
    online: 'bg-emerald-500 text-emerald-100',
    offline: 'bg-slate-600 text-slate-100',
    warning: 'bg-amber-500 text-amber-100',
    error: 'bg-red-500 text-red-100',
  }

  return (
    <span className={`inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-semibold ${statusColors[status]}`}>
      <span className={`w-2 h-2 rounded-full ${status === 'online' ? 'animate-pulse' : ''}`} />
      {label || status}
    </span>
  )
}

/**
 * Loading Skeleton
 */
export const SkeletonCard = () => (
  <motion.div
    initial={{ opacity: 0 }}
    animate={{ opacity: 1 }}
    className="card"
  >
    <div className="space-y-4">
      <div className="skeleton-text w-1/3" />
      <div className="skeleton-text w-full" />
      <div className="skeleton-box" />
    </div>
  </motion.div>
)

/**
 * Data Table
 */
export const DataTable = ({ columns, data, loading }) => {
  if (loading) {
    return (
      <div className="space-y-2">
        {[...Array(5)].map((_, i) => (
          <div key={i} className="skeleton-text w-full h-12" />
        ))}
      </div>
    )
  }

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-slate-700 border-opacity-30">
            {columns.map((col) => (
              <th key={col.key} className="px-4 py-3 text-left text-slate-400 font-semibold">
                {col.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.map((row, i) => (
            <motion.tr
              key={i}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: i * 0.05 }}
              className="border-b border-slate-700 border-opacity-20 hover:bg-slate-800 hover:bg-opacity-30 transition-colors"
            >
              {columns.map((col) => (
                <td key={col.key} className="px-4 py-3 text-slate-300">
                  {col.render ? col.render(row[col.key], row) : row[col.key]}
                </td>
              ))}
            </motion.tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
