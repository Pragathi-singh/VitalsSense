import { useState, useEffect } from 'react'
import { motion } from 'framer-motion'
import {
  Settings as SettingsIcon,
  Camera,
  Bell,
  Moon,
  Clock,
  Lock,
  Save,
  LogOut,
} from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { useAuthStore } from '../store/authStore'
import MainLayout from '../layouts/MainLayout'

const Settings = () => {
  const navigate = useNavigate()
  const { logout } = useAuthStore()
  const [settings, setSettings] = useState({
    cameraIndex: 0,
    notifications: true,
    darkMode: true,
    updateInterval: 100,
    dataSharing: false,
  })
  const [cameras, setCameras] = useState([])
  const [saved, setSaved] = useState(false)

  useEffect(() => {
    loadSettings()
    loadCameras()
  }, [])

  const loadSettings = () => {
    const saved = localStorage.getItem('vitalsense_settings')
    if (saved) {
      setSettings(JSON.parse(saved))
    }
  }

  const loadCameras = async () => {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices()
      const videoDevices = devices.filter((device) => device.kind === 'videoinput')
      setCameras(videoDevices)
    } catch (error) {
      console.log('Could not enumerate cameras:', error)
    }
  }

  const handleSettingChange = (key, value) => {
    setSettings((prev) => ({
      ...prev,
      [key]: value,
    }))
    setSaved(false)
  }

  const handleSave = () => {
    localStorage.setItem('vitalsense_settings', JSON.stringify(settings))
    setSaved(true)
    setTimeout(() => setSaved(false), 2000)
  }

  const handleLogout = () => {
    logout()
    navigate('/login')
  }

  const settingGroups = [
    {
      title: 'Monitoring Settings',
      icon: Camera,
      color: 'from-cyan-500 to-blue-500',
      settings: [
        {
          label: 'Camera Selection',
          description: 'Choose which camera to use for monitoring',
          type: 'select',
          key: 'cameraIndex',
          options:
            cameras.length > 0
              ? cameras.map((cam, idx) => ({
                  label: cam.label || `Camera ${idx + 1}`,
                  value: idx,
                }))
              : [{ label: 'Default Camera', value: 0 }],
        },
        {
          label: 'Update Interval',
          description: 'How often to update measurements (milliseconds)',
          type: 'number',
          key: 'updateInterval',
          min: 50,
          max: 500,
        },
      ],
    },
    {
      title: 'Notification Settings',
      icon: Bell,
      color: 'from-purple-500 to-pink-500',
      settings: [
        {
          label: 'Enable Notifications',
          description: 'Receive alerts for abnormal readings',
          type: 'toggle',
          key: 'notifications',
        },
      ],
    },
    {
      title: 'Display Settings',
      icon: Moon,
      color: 'from-blue-500 to-cyan-500',
      settings: [
        {
          label: 'Dark Mode',
          description: 'Medical interface uses dark theme',
          type: 'toggle',
          key: 'darkMode',
        },
      ],
    },
    {
      title: 'Privacy Settings',
      icon: Lock,
      color: 'from-green-500 to-emerald-500',
      settings: [
        {
          label: 'Share Data with Healthcare Providers',
          description: 'Allow authorized healthcare providers to access your data',
          type: 'toggle',
          key: 'dataSharing',
        },
      ],
    },
  ]

  return (
    <MainLayout>
      <div className="space-y-8">
        {/* Header */}
        <motion.div
          initial={{ opacity: 0, y: -20 }}
          animate={{ opacity: 1, y: 0 }}
        >
          <h1 className="text-3xl font-bold text-white">Settings</h1>
          <p className="text-slate-400 mt-2">Configure your VitalSense monitoring preferences</p>
        </motion.div>

        {/* Settings Groups */}
        {settingGroups.map((group, groupIndex) => {
          const GroupIcon = group.icon
          return (
            <motion.div
              key={groupIndex}
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.1 * (groupIndex + 1) }}
              className="bg-slate-800/50 border border-slate-700 rounded-2xl p-8 overflow-hidden"
            >
              {/* Group Header */}
              <div className={`flex items-center gap-3 mb-6 pb-4 border-b border-slate-700`}>
                <div className={`p-3 bg-gradient-to-br ${group.color} rounded-lg`}>
                  <GroupIcon className="w-5 h-5 text-white" />
                </div>
                <h2 className="text-xl font-semibold text-white">{group.title}</h2>
              </div>

              {/* Settings */}
              <div className="space-y-6">
                {group.settings.map((setting, idx) => (
                  <div key={idx} className="flex items-center justify-between p-4 rounded-lg hover:bg-slate-700/30 transition-colors">
                    <div>
                      <h3 className="text-white font-medium">{setting.label}</h3>
                      <p className="text-slate-400 text-sm mt-1">{setting.description}</p>
                    </div>

                    {/* Input Controls */}
                    {setting.type === 'toggle' && (
                      <button
                        onClick={() => handleSettingChange(setting.key, !settings[setting.key])}
                        className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors ${
                          settings[setting.key] ? 'bg-cyan-500' : 'bg-slate-600'
                        }`}
                      >
                        <span
                          className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
                            settings[setting.key] ? 'translate-x-6' : 'translate-x-1'
                          }`}
                        />
                      </button>
                    )}

                    {setting.type === 'select' && (
                      <select
                        value={settings[setting.key]}
                        onChange={(e) =>
                          handleSettingChange(setting.key, parseInt(e.target.value))
                        }
                        className="px-4 py-2 bg-slate-700 border border-slate-600 rounded-lg text-white focus:outline-none focus:border-cyan-500"
                      >
                        {setting.options.map((option) => (
                          <option key={option.value} value={option.value}>
                            {option.label}
                          </option>
                        ))}
                      </select>
                    )}

                    {setting.type === 'number' && (
                      <input
                        type="number"
                        min={setting.min}
                        max={setting.max}
                        value={settings[setting.key]}
                        onChange={(e) =>
                          handleSettingChange(setting.key, parseInt(e.target.value))
                        }
                        className="w-24 px-4 py-2 bg-slate-700 border border-slate-600 rounded-lg text-white focus:outline-none focus:border-cyan-500"
                      />
                    )}
                  </div>
                ))}
              </div>
            </motion.div>
          )
        })}

        {/* Save Button */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.5 }}
          className="flex gap-4"
        >
          <button
            onClick={handleSave}
            className="flex-1 px-6 py-3 bg-cyan-500 hover:bg-cyan-600 text-white rounded-lg font-semibold transition-colors flex items-center justify-center gap-2"
          >
            <Save className="w-5 h-5" />
            Save Settings
          </button>

          {saved && (
            <motion.div
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              className="px-4 py-3 bg-green-500/10 border border-green-500/30 rounded-lg text-green-400 text-sm font-medium"
            >
              ✓ Settings saved
            </motion.div>
          )}
        </motion.div>

        {/* Danger Zone */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.6 }}
          className="bg-red-500/10 border border-red-500/30 rounded-2xl p-8"
        >
          <h2 className="text-xl font-semibold text-red-300 mb-4 flex items-center gap-2">
            <SettingsIcon className="w-5 h-5" />
            Account Actions
          </h2>

          <button
            onClick={handleLogout}
            className="w-full px-6 py-3 bg-red-500/20 hover:bg-red-500/30 text-red-300 rounded-lg font-semibold transition-colors flex items-center justify-center gap-2 border border-red-500/50"
          >
            <LogOut className="w-5 h-5" />
            Logout
          </button>

          <p className="text-red-300/70 text-sm mt-4">
            You will be returned to the login page and your session will be terminated.
          </p>
        </motion.div>

        {/* Info Footer */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.7 }}
          className="bg-blue-500/10 border border-blue-500/30 rounded-lg p-4"
        >
          <p className="text-blue-300 text-sm">
            <strong>Privacy Notice:</strong> Your health data is encrypted and stored securely.
            Settings are saved locally on this device.
          </p>
        </motion.div>
      </div>
    </MainLayout>
  )
}

export default Settings
