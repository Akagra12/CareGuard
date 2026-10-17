import { useNavigate, useLocation } from 'react-router-dom';
import { useAuth } from '../context/AuthContext';

const NAV_ITEMS = {
  patient: [
    { id: 'chat', icon: '💬', label: 'AI Consultation', path: '/portal/chat' },
    { id: 'reports', icon: '📋', label: 'My Reports', path: '/portal/reports' },
    { id: 'history', icon: '🕒', label: 'Visit History', path: '/portal/history' },
  ],
  clinician: [
    { id: 'dashboard', icon: '🏥', label: 'Patient Dashboard', path: '/dashboard' },
    { id: 'triage', icon: '🚨', label: 'Triage Queue', path: '/dashboard/triage' },
    { id: 'alerts', icon: '🔔', label: 'Active Alerts', path: '/dashboard/alerts', badge: true },
    { id: 'analytics', icon: '📊', label: 'Analytics', path: '/dashboard/analytics' },
  ],
  admin: [
    { id: 'dashboard', icon: '🏥', label: 'Overview', path: '/dashboard' },
    { id: 'patients', icon: '👥', label: 'All Patients', path: '/dashboard/patients' },
    { id: 'alerts', icon: '🔔', label: 'Alerts', path: '/dashboard/alerts', badge: true },
    { id: 'analytics', icon: '📊', label: 'Analytics', path: '/dashboard/analytics' },
  ],
};

export default function Sidebar({ alertCount = 0 }) {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();

  const role = user?.role || 'patient';
  const navItems = NAV_ITEMS[role] || NAV_ITEMS.patient;

  const initials = user?.name
    ? user.name.split(' ').map((n) => n[0]).join('').toUpperCase().slice(0, 2)
    : 'U';

  return (
    <aside className="sidebar">
      {/* Logo */}
      <div className="sidebar-logo">
        <div className="sidebar-logo-icon">🏥</div>
        <div className="sidebar-logo-text">
          <h2>HealthGuard</h2>
          <span>AI Medical System</span>
        </div>
      </div>

      {/* Navigation */}
      <nav className="sidebar-nav">
        <div className="sidebar-section-title">Navigation</div>
        {navItems.map((item) => (
          <button
            key={item.id}
            className={`nav-item ${location.pathname === item.path || (item.path !== '/' && location.pathname.startsWith(item.path)) ? 'active' : ''}`}
            onClick={() => navigate(item.path)}
          >
            <span className="nav-icon">{item.icon}</span>
            <span>{item.label}</span>
            {item.badge && alertCount > 0 && (
              <span className="nav-badge">{alertCount}</span>
            )}
          </button>
        ))}

        <div className="sidebar-section-title" style={{ marginTop: 12 }}>System</div>
        <button
          className="nav-item"
          onClick={() => navigate(role === 'patient' ? '/portal/profile' : '/dashboard/settings')}
        >
          <span className="nav-icon">⚙️</span>
          <span>Settings</span>
        </button>
        <button className="nav-item" onClick={logout}>
          <span className="nav-icon">🚪</span>
          <span>Sign Out</span>
        </button>
      </nav>

      {/* Footer user info */}
      <div className="sidebar-footer">
        <div className="sidebar-user" onClick={() => navigate(role === 'patient' ? '/portal/profile' : '/dashboard/settings')}>
          <div className="user-avatar">{initials}</div>
          <div className="user-info">
            <div className="user-name">{user?.name || 'User'}</div>
            <div className="user-role">{role.charAt(0).toUpperCase() + role.slice(1)}</div>
          </div>
          <span style={{ color: 'var(--text-muted)', fontSize: 14 }}>›</span>
        </div>
      </div>
    </aside>
  );
}
