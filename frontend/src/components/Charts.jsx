import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, AreaChart, Area } from 'recharts'
import { motion } from 'framer-motion'

export const BPMChart = ({ data }) => {
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      className="metric-card"
    >
      <h3 className="text-xl font-bold text-white mb-4">Heart Rate Trend</h3>
      <ResponsiveContainer width="100%" height={300}>
        <AreaChart data={data}>
          <defs>
            <linearGradient id="colorBPM" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#8884d8" stopOpacity={0.8} />
              <stop offset="95%" stopColor="#8884d8" stopOpacity={0} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.2)" />
          <XAxis stroke="rgba(255,255,255,0.6)" />
          <YAxis stroke="rgba(255,255,255,0.6)" />
          <Tooltip
            contentStyle={{
              backgroundColor: 'rgba(0,0,0,0.8)',
              border: 'none',
              borderRadius: '8px',
              color: '#fff',
            }}
          />
          <Area type="monotone" dataKey="bpm" stroke="#8884d8" fillOpacity={1} fill="url(#colorBPM)" />
        </AreaChart>
      </ResponsiveContainer>
    </motion.div>
  )
}

export const FFTChart = ({ data }) => {
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: 0.1 }}
      className="metric-card"
    >
      <h3 className="text-xl font-bold text-white mb-4">Frequency Spectrum (FFT)</h3>
      <ResponsiveContainer width="100%" height={300}>
        <LineChart data={data}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.2)" />
          <XAxis stroke="rgba(255,255,255,0.6)" label={{ value: 'Frequency (Hz)', fill: 'white' }} />
          <YAxis stroke="rgba(255,255,255,0.6)" label={{ value: 'Magnitude', fill: 'white', angle: -90 }} />
          <Tooltip
            contentStyle={{
              backgroundColor: 'rgba(0,0,0,0.8)',
              border: 'none',
              borderRadius: '8px',
              color: '#fff',
            }}
          />
          <Line type="monotone" dataKey="magnitude" stroke="#82ca9d" isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </motion.div>
  )
}

export const SignalChart = ({ data, label = 'Signal' }) => {
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      className="metric-card"
    >
      <h3 className="text-xl font-bold text-white mb-4">{label}</h3>
      <ResponsiveContainer width="100%" height={250}>
        <LineChart data={data}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.2)" />
          <XAxis stroke="rgba(255,255,255,0.6)" />
          <YAxis stroke="rgba(255,255,255,0.6)" />
          <Tooltip
            contentStyle={{
              backgroundColor: 'rgba(0,0,0,0.8)',
              border: 'none',
              borderRadius: '8px',
              color: '#fff',
            }}
          />
          <Line type="monotone" dataKey="value" stroke="#ffc658" isAnimationActive={false} dot={false} />
        </LineChart>
      </ResponsiveContainer>
    </motion.div>
  )
}
