import { useEffect } from 'react'
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import { useAuthStore } from './store/authStore'
import Onboarding from './pages/Onboarding'
import ProtectedRoute from './components/ProtectedRoute'

// Protected Pages
import Dashboard from './pages/Dashboard'
import Monitoring from './pages/Monitoring'
import Insights from './pages/Insights'
import History from './pages/History'
import Profile from './pages/Profile'
import Settings from './pages/Settings'
import Login from './pages/Login'
import Signup from './pages/Signup'
import ChatAssistant from './pages/ChatAssistant'
import Landing from './pages/Landing'
import Reports from './pages/Reports'
import Toast from './components/Toast'
import ErrorBoundary from './components/ErrorBoundary'

import './styles/globals.css'

function App() {
  const { initialize } = useAuthStore()

  useEffect(() => {
    initialize()
  }, [])

  return (
    <ErrorBoundary>
    <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <Toast />
      <Routes>
        <Route path="/" element={<Landing />} />
        <Route path="/welcome" element={<Landing />} />
        <Route path="/login" element={<Login />} />
        <Route path="/signup" element={<Signup />} />
        <Route path="/onboarding" element={<Onboarding />} />
        <Route path="/intake" element={<Onboarding />} />
        <Route path="/medical-profile" element={<Profile />} />

        {/* Protected Routes */}
        <Route element={<ProtectedRoute />}>
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/monitoring" element={<Monitoring />} />
          <Route path="/insights" element={<Insights />} />
          <Route path="/analytics" element={<Navigate to="/dashboard" replace />} />
          <Route path="/history" element={<History />} />
          <Route path="/profile" element={<Profile />} />
          <Route path="/settings" element={<Settings />} />
          <Route path="/chat" element={<ChatAssistant />} />
          <Route path="/reports" element={<Reports />} />
        </Route>

        {/* Redirect unknown paths */}
        <Route path="*" element={<Navigate to="/welcome" replace />} />
      </Routes>
    </BrowserRouter>
    </ErrorBoundary>
  )
}

export default App
