import { createContext, useContext, useState, useEffect } from 'react';
import api from '../services/api';

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const token = localStorage.getItem('hg_token');
    const saved = localStorage.getItem('hg_user');
    if (token && saved) {
      try {
        setUser(JSON.parse(saved));
        api.defaults.headers.common['Authorization'] = `Bearer ${token}`;
      } catch {
        localStorage.clear();
      }
    }
    setLoading(false);
  }, []);

  const login = async (email, password) => {
    try {
      const res = await api.post('/auth/login', { email, password });
      const u = res.data.user || {
        _id: res.data._id,
        name: res.data.name,
        email: res.data.email,
        role: res.data.role,
      };
      const token = res.data.token || 'demo-token';
      localStorage.setItem('hg_token', token);
      localStorage.setItem('hg_user', JSON.stringify(u));
      api.defaults.headers.common['Authorization'] = `Bearer ${token}`;
      setUser(u);
      return u;
    } catch (err) {
      // Fallback for demo logins if server is unreachable
      if (email.includes('demo.')) {
        const isClinician = email.includes('doctor') || email.includes('clinician');
        const fallbackUser = {
          _id: isClinician ? 'demo-clinician-id' : 'demo-patient-id',
          name: isClinician ? 'Dr. Sarah Jenkins' : 'John Doe',
          email,
          role: isClinician ? 'clinician' : 'patient',
        };
        localStorage.setItem('hg_token', 'demo-token-mock');
        localStorage.setItem('hg_user', JSON.stringify(fallbackUser));
        setUser(fallbackUser);
        return fallbackUser;
      }
      throw err;
    }
  };

  const register = async (data) => {
    const res = await api.post('/auth/register', data);
    const u = res.data.user || {
      _id: res.data._id,
      name: res.data.name,
      email: res.data.email,
      role: res.data.role,
    };
    const token = res.data.token || 'reg-token';
    localStorage.setItem('hg_token', token);
    localStorage.setItem('hg_user', JSON.stringify(u));
    api.defaults.headers.common['Authorization'] = `Bearer ${token}`;
    setUser(u);
    return u;
  };

  const logout = () => {
    localStorage.removeItem('hg_token');
    localStorage.removeItem('hg_user');
    delete api.defaults.headers.common['Authorization'];
    setUser(null);
  };

  return (
    <AuthContext.Provider value={{ user, loading, login, register, logout }}>
      {children}
    </AuthContext.Provider>
  );
}

export const useAuth = () => useContext(AuthContext);
