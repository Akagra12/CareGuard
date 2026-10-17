/* RiskGauge — animated SVG ring showing 0-100% risk */
export default function RiskGauge({ score = 0, size = 160 }) {
  const risk = Math.min(100, Math.max(0, score));
  const radius = size / 2 - 14;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (risk / 100) * circumference;

  const getColor = (r) => {
    if (r >= 75) return '#ef4444';
    if (r >= 50) return '#f97316';
    if (r >= 25) return '#eab308';
    return '#22c55e';
  };

  const getLabel = (r) => {
    if (r >= 75) return { text: 'Critical', cls: 'risk-critical' };
    if (r >= 50) return { text: 'High Risk', cls: 'risk-high' };
    if (r >= 25) return { text: 'Moderate', cls: 'risk-medium' };
    return { text: 'Low Risk', cls: 'risk-low' };
  };

  const color = getColor(risk);
  const label = getLabel(risk);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 8 }}>
      <div style={{ position: 'relative', width: size, height: size }}>
        <svg width={size} height={size} style={{ transform: 'rotate(-90deg)' }}>
          {/* Background track */}
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke="rgba(255,255,255,0.06)"
            strokeWidth="10"
          />
          {/* Glow ring */}
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke={color}
            strokeWidth="10"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={offset}
            style={{
              transition: 'stroke-dashoffset 1s cubic-bezier(0.4,0,0.2,1), stroke 0.5s ease',
              filter: `drop-shadow(0 0 8px ${color})`,
            }}
          />
        </svg>
        {/* Center content */}
        <div style={{
          position: 'absolute',
          inset: 0,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
        }}>
          <div className={`risk-percent ${label.cls}`} style={{ fontSize: size * 0.22 }}>
            {risk}
          </div>
          <div style={{ fontSize: 10, color: 'var(--text-muted)', fontWeight: 600 }}>%</div>
        </div>
      </div>
      <div className={`badge ${
        risk >= 75 ? 'badge-critical' :
        risk >= 50 ? 'badge-high' :
        risk >= 25 ? 'badge-medium' : 'badge-low'
      }`}>
        {label.text}
      </div>
    </div>
  );
}
