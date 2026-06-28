import { motion } from 'framer-motion'

export const MetricCard = ({ title, value, unit = '', status = 'normal', icon: Icon }) => {
  const statusColors = {
    normal: 'from-green-400 to-blue-500',
    warning: 'from-yellow-400 to-orange-500',
    danger: 'from-red-400 to-pink-500',
  }

  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.9 }}
      animate={{ opacity: 1, scale: 1 }}
      className={`bg-gradient-to-br ${statusColors[status]} p-6 rounded-lg shadow-lg text-white`}
    >
      <div className="flex items-center justify-between">
        <div>
          <p className="text-sm font-semibold opacity-90">{title}</p>
          <h3 className="text-3xl font-bold mt-2">
            {value}
            <span className="text-lg ml-2">{unit}</span>
          </h3>
        </div>
        {Icon && <Icon className="text-5xl opacity-30" />}
      </div>
    </motion.div>
  )
}

export const HealthIndicator = ({ label, value, maxValue = 100 }) => {
  const percentage = (value / maxValue) * 100

  return (
    <motion.div
      initial={{ opacity: 0, x: -20 }}
      animate={{ opacity: 1, x: 0 }}
      className="mb-4"
    >
      <div className="flex justify-between mb-2">
        <span className="text-sm font-semibold text-white">{label}</span>
        <span className="text-sm font-bold text-white">{value}</span>
      </div>
      <div className="w-full bg-gray-700 rounded-full h-3">
        <motion.div
          initial={{ width: 0 }}
          animate={{ width: `${percentage}%` }}
          transition={{ duration: 1 }}
          className="bg-gradient-to-r from-green-400 to-blue-500 h-3 rounded-full"
        />
      </div>
    </motion.div>
  )
}

export const StatusBadge = ({ status, message }) => {
  const statusStyles = {
    idle: 'bg-gray-500',
    processing: 'bg-yellow-500',
    success: 'bg-green-500',
    error: 'bg-red-500',
  }

  return (
    <motion.div
      animate={{ opacity: [1, 0.7, 1] }}
      transition={{ duration: 2, repeat: Infinity }}
      className={`${statusStyles[status]} text-white px-4 py-2 rounded-full text-sm font-semibold inline-block`}
    >
      {message}
    </motion.div>
  )
}

export const LoadingSpinner = () => {
  return (
    <motion.div
      animate={{ rotate: 360 }}
      transition={{ duration: 1, repeat: Infinity, ease: 'linear' }}
      className="w-12 h-12 border-4 border-blue-500 border-t-transparent rounded-full"
    />
  )
}
