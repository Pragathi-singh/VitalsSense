import React, { useState, useEffect } from 'react'
import { useNavigate } from 'react-router-dom'
import { motion } from 'framer-motion'
import { Bell, User, Wifi, CheckCircle2, Clock, LogOut } from 'lucide-react'
import { useAuthStore } from '../store/authStore'

const Navbar = () => {
  const [time, setTime] = useState(new Date())
  const [notifications, setNotifications] = useState([])
  const [showNotifications, setShowNotifications] = useState(false)
  const navigate = useNavigate()
  const { user, logout, healthProfile } = useAuthStore()

  useEffect(() => {
    const timer = setInterval(() => setTime(new Date()), 1000)
    return () => clearInterval(timer)
  }, [])

  const formattedTime = time.toLocaleTimeString('en-US', {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })

  const formattedDate = time.toLocaleDateString('en-US', {
    weekday: 'short',
    month: 'short',
    day: 'numeric',
  })

  const handleLogout = async () => {
    await logout()
    navigate('/login')
  }

  return (
    <motion.nav
      initial={{ y: -20, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      transition={{ duration: 0.4 }}
      className="glass-dark border-b border-slate-700 border-opacity-30 sticky top-0 z-30"
    >
      <div className="container-max py-4">
        <div className="flex items-center justify-between gap-8">
          {/* Left - System Time */}
          <div className="flex items-center gap-3 text-slate-300">
            <motion.div animate={{ rotate: 360 }} transition={{ duration: 2, repeat: Infinity }}>
              <Clock size={20} className="text-neon-cyan" />
            </motion.div>
            <div className="hidden sm:block">
              <p className="text-sm font-semibold text-neon-cyan">{formattedTime}</p>
              <p className="text-xs text-slate-500">{formattedDate}</p>
            </div>
          </div>

          {/* Right - Actions */}
          <div className="flex items-center gap-4">
            <div className="hidden lg:block text-right">
              <p className="text-sm font-semibold text-slate-100">{user?.name || 'Patient'}</p>
              <p className="text-xs text-slate-500">{healthProfile?.onboardingComplete ? 'Profile synced' : 'Profile pending'}</p>
            </div>
            {/* Notifications */}
            <div className="relative">
              <motion.button
                whileHover={{ scale: 1.1 }}
                whileTap={{ scale: 0.95 }}
                onClick={() => setShowNotifications(!showNotifications)}
                className="relative p-2.5 glass rounded-lg hover:bg-slate-800 transition-colors"
              >
                <Bell size={20} className="text-neon-cyan" />
                {notifications.length > 0 && (
                  <motion.span
                    initial={{ scale: 0 }}
                    animate={{ scale: 1 }}
                    className="absolute top-1 right-1 w-2 h-2 bg-red-500 rounded-full"
                  />
                )}
              </motion.button>

              {/* Notification Dropdown */}
              {showNotifications && (
                <motion.div
                  initial={{ opacity: 0, y: -10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                  className="absolute right-0 mt-2 w-80 glass-dark rounded-xl border border-slate-700 overflow-hidden"
                >
                  <div className="p-4 border-b border-slate-700 border-opacity-30">
                    <h3 className="text-sm font-semibold text-slate-200">Notifications</h3>
                  </div>
                  <div className="max-h-96 overflow-y-auto hidden-scroll">
                    {notifications.length === 0 ? (
                      <div className="p-8 text-center text-slate-500">
                        <p className="text-sm">No notifications yet</p>
                      </div>
                    ) : (
                      <div className="space-y-2 p-2">
                        {notifications.map((notif, i) => (
                          <div key={i} className="p-3 rounded-lg hover:bg-slate-800 bg-opacity-50 transition-colors">
                            <p className="text-sm text-slate-300">{notif.message}</p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </motion.div>
              )}
            </div>

            {/* Profile */}
            <motion.button
              whileHover={{ scale: 1.1 }}
              whileTap={{ scale: 0.95 }}
              onClick={handleLogout}
              className="p-2.5 glass rounded-lg hover:bg-slate-800 transition-colors"
              title="Logout"
            >
              <LogOut size={20} className="text-neon-blue" />
            </motion.button>
          </div>
        </div>
      </div>
    </motion.nav>
  )
}

export default Navbar
