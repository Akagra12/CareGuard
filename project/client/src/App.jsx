import { lazy, Suspense } from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { AuthProvider, useAuth } from './context/AuthContext';
import RiskAssessmentDemo from './pages/RiskAssessmentDemo';

// Lazy-loaded secondary routes for bundle optimization
const HowItWorksPage = lazy(() => import('./pages/HowItWorksPage'));
const AboutModelPage = lazy(() => import('./pages/AboutModelPage'));
const AssessmentHistory = lazy(() => import('./pages/AssessmentHistory'));
const LandingPage = lazy(() => import('./pages/LandingPage'));
const LoginPage = lazy(() => import('./pages/LoginPage'));
const RegisterPage = lazy(() => import('./pages/RegisterPage'));
const ClinicianDashboard = lazy(() => import('./pages/ClinicianDashboard'));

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
    <Suspense fallback={
      <div className="loading-overlay">
        <div className="loading-card">
          <div className="spinner-lg" />
          <div style={{ fontWeight: 600 }}>Loading view...</div>
        </div>
      </div>
    }>
      <Routes>
        {/* Primary Minimal Patient Risk Assessment Demo & Visual Guides */}
        <Route path="/" element={<RiskAssessmentDemo />} />
        <Route path="/demo" element={<RiskAssessmentDemo />} />
        <Route path="/risk-assessment" element={<RiskAssessmentDemo />} />
        <Route path="/history" element={<AssessmentHistory />} />
        <Route path="/about" element={<AboutModelPage />} />
        <Route path="/about-model" element={<AboutModelPage />} />
        <Route path="/how-it-works" element={<HowItWorksPage />} />

        {/* Optional Secondary Views & Legacy Access */}
        <Route path="/clinician" element={<ClinicianDashboard />} />
        <Route path="/dashboard" element={<AssessmentHistory />} />
        <Route path="/landing" element={<LandingPage />} />
        <Route path="/login" element={<AuthRedirect><LoginPage /></AuthRedirect>} />
        <Route path="/register" element={<AuthRedirect><RegisterPage /></AuthRedirect>} />

        {/* Fallback to Primary Demo */}
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Suspense>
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
