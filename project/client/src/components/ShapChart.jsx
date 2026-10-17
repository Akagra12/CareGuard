import React from 'react';

/**
 * SHAP & Clinical Feature Attribution Display
 * Renders mathematical feature contributions towards the patient risk prediction
 * Supports both tabular physiological indicators and text token saliency
 */
export default function ShapChart({ features = [], textTokens = [] }) {
  if ((!features || features.length === 0) && (!textTokens || textTokens.length === 0)) {
    return null;
  }

  // Calculate maximum contribution for relative scaling
  const getContrib = (f) => {
    if (f.contribution !== undefined && f.contribution !== null) return Number(f.contribution);
    if (f.importance !== undefined && f.importance !== null) return Number(f.importance);
    return Number(f.value || 0);
  };

  const validFeatures = features.filter((f) => !isNaN(getContrib(f)));
  const maxContrib = validFeatures.length > 0
    ? Math.max(...validFeatures.map((f) => Math.abs(getContrib(f))), 0.001)
    : 1;

  return (
    <div className="flex-col gap-sm" style={{ marginTop: 12 }}>
      <div className="section-title" style={{ fontSize: '0.95rem', fontWeight: 600, color: 'var(--text-primary)' }}>
        🔬 AI Attribution — Contributing Factors
      </div>

      {/* Tabular Factors */}
      {validFeatures.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8, marginTop: 4 }}>
          {validFeatures.slice(0, 8).map((feat, i) => {
            const contrib = getContrib(feat);
            const pct = Math.min(100, Math.max(5, (Math.abs(contrib) / maxContrib) * 100));
            const isPositive = contrib >= 0;
            const displayName = (feat.feature || feat.name || `Feature ${i + 1}`).replace(/_/g, ' ');

            return (
              <div
                key={i}
                style={{
                  display: 'grid',
                  gridTemplateColumns: '170px 1fr 65px',
                  alignItems: 'center',
                  gap: 10,
                  fontSize: '0.85rem'
                }}
              >
                <div
                  style={{
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                    whiteSpace: 'nowrap',
                    color: 'var(--text-secondary)'
                  }}
                  title={displayName}
                >
                  {displayName}
                </div>
                <div
                  style={{
                    height: 8,
                    background: 'var(--bg-tertiary, #2a2d3d)',
                    borderRadius: 4,
                    overflow: 'hidden',
                    position: 'relative'
                  }}
                >
                  <div
                    style={{
                      height: '100%',
                      width: `${pct}%`,
                      background: isPositive
                        ? 'linear-gradient(90deg, #ef4444, #dc2626)'
                        : 'linear-gradient(90deg, #10b981, #059669)',
                      borderRadius: 4,
                      transition: 'width 0.4s ease'
                    }}
                  />
                </div>
                <div
                  style={{
                    textAlign: 'right',
                    fontWeight: 600,
                    fontFamily: 'monospace',
                    color: isPositive ? '#ef4444' : '#10b981'
                  }}
                >
                  {isPositive ? '+' : ''}{contrib.toFixed(3)}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Clinical Text Token Attributions (Phase 3 & 4) */}
      {textTokens && textTokens.length > 0 && (
        <div style={{ marginTop: 10 }}>
          <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-muted)', marginBottom: 6 }}>
            Clinical Note Token Attribution (ClinicalBERT):
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
            {textTokens.slice(0, 25).map((tok, idx) => {
              const imp = Number(tok.importance || 0.1);
              const isHighlight = imp > 0.4;
              return (
                <span
                  key={idx}
                  style={{
                    padding: '2px 6px',
                    borderRadius: 4,
                    fontSize: '0.75rem',
                    background: isHighlight ? 'rgba(239, 68, 68, 0.2)' : 'rgba(255, 255, 255, 0.05)',
                    color: isHighlight ? '#ef4444' : 'var(--text-secondary)',
                    border: isHighlight ? '1px solid rgba(239, 68, 68, 0.4)' : '1px solid transparent',
                    fontWeight: isHighlight ? 600 : 400
                  }}
                >
                  {tok.token.replace('##', '')}
                </span>
              );
            })}
          </div>
        </div>
      )}

      <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: 6, lineHeight: 1.3 }}>
        Note: Attribution reflects mathematical model weights. Always corroborate with clinical examination.
      </div>
    </div>
  );
}
