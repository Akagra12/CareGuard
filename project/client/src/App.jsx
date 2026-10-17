import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { AuthProvider, useAuth } from './context/AuthContext';
import RiskAssessmentDemo from './pages/RiskAssessmentDemo';
import HowItWorksPage from './pages/HowItWorksPage';
import AboutModelPage from './pages/AboutModelPage';
import LandingPage from './pages/LandingPage';
import LoginPage from './pages/LoginPage';
import RegisterPage from './pages/RegisterPage';
import PatientChatPage from './pages/PatientChatPage';
import ClinicianDashboard from './pages/ClinicianDashboard';

function ProtectedRoute({ children, allowedRoles }) {
  const { user, loading } = useAuth();

  if (loading) {
    return (
      <div className="loading-overlay">
        <div className="loading-card">
          <div className="spinner-lg" />
          <div style={{ fontWeight: 600 }}>Loading CareGuard AI...</div>
        </div>
      </div>
    );
  }

  if (!user) return <Navigate to="/login" replace />;
  if (allowedRoles && !allowedRoles.includes(user.role)) {
    return <Navigate to="/" replace />;
  }
  return children;
}

function AuthRedirect({ children }) {
  const { user, loading } = useAuth();
  if (loading) return null;
  if (user) return <Navigate to="/" replace />;
  return children;
}

function AppRoutes() {
  return (
    <Routes>
      {/* Primary Minimal Patient Risk Assessment Demo & Visual Guides */}
      <Route path="/" element={<RiskAssessmentDemo />} />
      <Route path="/demo" element={<RiskAssessmentDemo />} />
      <Route path="/risk-assessment" element={<RiskAssessmentDemo />} />
      <Route path="/how-it-works" element={<HowItWorksPage />} />
      <Route path="/about-model" element={<AboutModelPage />} />

      {/* Optional Secondary Views & Legacy Access */}
      <Route path="/clinician" element={<ClinicianDashboard />} />
      <Route path="/landing" element={<LandingPage />} />
      <Route path="/login" element={<AuthRedirect><LoginPage /></AuthRedirect>} />
      <Route path="/register" element={<AuthRedirect><RegisterPage /></AuthRedirect>} />

      {/* Fallback to Primary Demo */}
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <div className="bg-mesh" />
        <AppRoutes />
      </AuthProvider>
    </BrowserRouter>
  );
}
