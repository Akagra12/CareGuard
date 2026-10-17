import axios from 'axios';

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || 'http://localhost:5000/api',
  timeout: 60000,
});

// Request interceptor — attach token if present
api.interceptors.request.use(
  (config) => {
    const token = localStorage.getItem('hg_token');
    if (token) {
      config.headers.Authorization = `Bearer ${token}`;
    }
    return config;
  },
  (err) => Promise.reject(err)
);

// Response interceptor — only redirect to login if user is on an authenticated page
api.interceptors.response.use(
  (res) => res,
  (err) => {
    if (err.response?.status === 401) {
      const path = window.location.pathname;
      const isPublicOrDemo = path === '/' || path === '/demo' || path === '/risk-assessment' || path === '/how-it-works' || path === '/about-model' || path === '/clinician' || path === '/landing' || path === '/login' || path === '/register';
      if (!isPublicOrDemo) {
        localStorage.removeItem('hg_token');
        localStorage.removeItem('hg_user');
        window.location.href = '/login';
      }
    }
    return Promise.reject(err);
  }
);

export default api;
