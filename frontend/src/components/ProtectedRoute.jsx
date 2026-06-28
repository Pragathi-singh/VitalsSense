import { useEffect } from 'react'
import { useNavigate, Outlet, useLocation } from 'react-router-dom'
import { useAuthStore } from '../store/authStore'
import { Loader } from 'lucide-react'

const ProtectedRoute = () => {
  const navigate = useNavigate()
  const location = useLocation()
  const { isAuthenticated, loading, initialized, initialize, healthProfile } = useAuthStore()
  const isGuest = localStorage.getItem('vitalsense_guest') === '1'

  useEffect(() => {
    initialize()
  }, [initialize])

  useEffect(() => {
    if (initialized && !loading && !isAuthenticated && !isGuest) {
      navigate('/login', { state: { from: location.pathname } })
    }
  }, [initialized, isAuthenticated, loading, isGuest, navigate, location])

  useEffect(() => {
    if (initialized && isAuthenticated && !isGuest && !loading && healthProfile && !healthProfile.onboardingComplete) {
      if (location.pathname !== '/onboarding' && location.pathname !== '/intake') {
        navigate('/onboarding')
      }
    }
  }, [initialized, isAuthenticated, loading, healthProfile, navigate, location])

  if (loading || !initialized) {
    return (
      <div className="min-h-screen bg-slate-950 flex items-center justify-center">
        <Loader className="w-8 h-8 text-cyan-400 animate-spin" />
      </div>
    )
  }

  if (!isAuthenticated && !isGuest) {
    return null
  }

  return <Outlet />
}

export default ProtectedRoute
