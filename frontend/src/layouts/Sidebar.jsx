import React, { useState } from 'react'
import { Link, useLocation } from 'react-router-dom'
import { motion, AnimatePresence } from 'framer-motion'
import {
  LayoutDashboard,
  Activity,
  Brain,
  History,
  User,
  Settings,
  FileText,
  ClipboardList,
  ChevronRight,
  Menu,
  X,
  Heart,
  MessageCircle,
} from 'lucide-react'

const menuItems = [
  { icon: LayoutDashboard, label: 'Dashboard', path: '/dashboard', color: 'from-cyan-400 to-blue-500' },
  { icon: Activity, label: 'Live Monitoring', path: '/monitoring', color: 'from-blue-500 to-purple-500' },
  { icon: ClipboardList, label: 'Medical Intake', path: '/intake', color: 'from-emerald-500 to-cyan-500' },
  { icon: MessageCircle, label: 'Health Assistant', path: '/chat', color: 'from-emerald-500 to-cyan-500' },
  { icon: Brain, label: 'AI Insights', path: '/insights', color: 'from-purple-500 to-pink-500' },
  { icon: History, label: 'History & Reports', path: '/history', color: 'from-cyan-400 to-emerald-500' },
  { icon: FileText, label: 'Reports', path: '/reports', color: 'from-blue-500 to-cyan-400' },
  { icon: User, label: 'Profile', path: '/profile', color: 'from-blue-500 to-purple-500' },
  { icon: Settings, label: 'Settings', path: '/settings', color: 'from-purple-500 to-pink-500' },
]

const Sidebar = () => {
  const [isOpen, setIsOpen] = useState(true)
  const [hoveredItem, setHoveredItem] = useState(null)
  const location = useLocation()

  const isActive = (path) => location.pathname === path

  return (
    <>
      {/* Mobile Toggle */}
      <button
        onClick={() => setIsOpen(!isOpen)}
        className="fixed top-4 left-4 z-50 lg:hidden glass p-2 rounded-lg"
      >
        {isOpen ? <X size={24} /> : <Menu size={24} />}
      </button>

      {/* Sidebar */}
      <AnimatePresence>
        {isOpen && (
          <motion.aside
            initial={{ x: -300 }}
            animate={{ x: 0 }}
            exit={{ x: -300 }}
            transition={{ duration: 0.3 }}
            className="fixed left-0 top-0 h-screen w-72 glass-dark border-r border-slate-700 border-opacity-30 overflow-y-auto hidden-scroll z-40 lg:relative lg:translate-x-0"
          >
            {/* Logo */}
            <div className="p-8 border-b border-slate-700 border-opacity-30">
              <motion.div
                initial={{ scale: 0.8, opacity: 0 }}
                animate={{ scale: 1, opacity: 1 }}
                transition={{ delay: 0.2 }}
                className="flex items-center gap-3"
              >
                <div className="relative">
                  <motion.div
                    animate={{ scale: [1, 1.2, 1] }}
                    transition={{ duration: 1.5, repeat: Infinity }}
                  >
                    <Heart size={32} className="text-neon-cyan" />
                  </motion.div>
                </div>
                <div>
                  <h1 className="text-2xl font-display font-bold gradient-text">VitalSense</h1>
                  <p className="text-xs text-slate-400">AI Healthcare Platform</p>
                </div>
              </motion.div>
            </div>

            {/* Navigation */}
            <nav className="p-4 space-y-2">
              {menuItems.map((item, index) => {
                const Icon = item.icon
                const active = isActive(item.path)

                return (
                  <motion.div
                    key={item.path}
                    initial={{ opacity: 0, x: -20 }}
                    animate={{ opacity: 1, x: 0 }}
                    transition={{ delay: index * 0.05 }}
                    onMouseEnter={() => setHoveredItem(item.path)}
                    onMouseLeave={() => setHoveredItem(null)}
                  >
                    <Link to={item.path}>
                      <div
                        className={`relative p-4 rounded-xl transition-all duration-300 group cursor-pointer ${
                          active
                            ? 'bg-gradient-to-r ' + item.color + ' text-slate-950 shadow-lg'
                            : 'text-slate-300 hover:bg-slate-800 hover:bg-opacity-50'
                        }`}
                      >
                        <div className="flex items-center justify-between">
                          <div className="flex items-center gap-3">
                            <Icon size={20} />
                            <span className="font-semibold">{item.label}</span>
                          </div>
                          {active && <ChevronRight size={18} />}
                        </div>

                        {/* Hover effect */}
                        <motion.div
                          initial={{ opacity: 0 }}
                          animate={{
                            opacity: hoveredItem === item.path && !active ? 0.1 : 0,
                          }}
                          className="absolute inset-0 bg-white rounded-xl"
                        />
                      </div>
                    </Link>
                  </motion.div>
                )
              })}
            </nav>

            {/* Footer */}
            <div className="absolute bottom-0 left-0 right-0 p-6 border-t border-slate-700 border-opacity-30 bg-gradient-to-t from-slate-950 to-transparent">
              <div className="text-xs text-slate-500 text-center space-y-2">
                <p className="font-semibold text-slate-400">VitalSense v1.0</p>
                <p>Advanced Remote PPG AI System</p>
              </div>
            </div>
          </motion.aside>
        )}
      </AnimatePresence>

      {/* Mobile overlay */}
      {isOpen && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          onClick={() => setIsOpen(false)}
          className="fixed inset-0 bg-black bg-opacity-50 z-30 lg:hidden"
        />
      )}
    </>
  )
}

export default Sidebar
