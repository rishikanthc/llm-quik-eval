import { useState } from 'react';
import type { SamplingParams } from '../types';

interface Props {
  params: SamplingParams;
  onChange: (params: SamplingParams) => void;
}

const PARAM_LABELS: Record<keyof SamplingParams, { label: string; step: number; min: number; max: number }> = {
  temperature: { label: 'Temperature', step: 0.05, min: 0, max: 2 },
  top_p: { label: 'Top P', step: 0.05, min: 0, max: 1 },
  top_k: { label: 'Top K', step: 1, min: 0, max: 200 },
  min_p: { label: 'Min P', step: 0.01, min: 0, max: 1 },
  repeat_penalty: { label: 'Repeat Penalty', step: 0.05, min: 1, max: 2 },
  n_predict: { label: 'Max Tokens', step: 64, min: 64, max: 4096 },
  seed: { label: 'Seed', step: 1, min: -1, max: 999999 },
};

export function SamplingConfig({ params, onChange }: Props) {
  const [open, setOpen] = useState(false);

  const update = (key: keyof SamplingParams, val: number) => {
    onChange({ ...params, [key]: val });
  };

  return (
    <div style={{ marginTop: 32 }}>
      <button
        onClick={() => setOpen(!open)}
        style={{
          fontSize: '0.75rem',
          textTransform: 'uppercase',
          letterSpacing: '0.1em',
          color: 'var(--text-secondary)',
          padding: 0,
          display: 'flex',
          alignItems: 'center',
          gap: 8,
        }}
      >
        <span style={{ fontSize: '0.6rem' }}>{open ? '\u25BC' : '\u25B6'}</span>
        Sampling Parameters
      </button>
      {open && (
        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))',
          gap: 20,
          marginTop: 16,
        }}>
          {(Object.keys(PARAM_LABELS) as (keyof SamplingParams)[]).map(key => {
            const cfg = PARAM_LABELS[key];
            return (
              <div key={key}>
                <label style={{
                  display: 'block',
                  fontSize: '0.75rem',
                  color: 'var(--text-secondary)',
                  marginBottom: 4,
                }}>{cfg.label}</label>
                <input
                  type="number"
                  value={params[key]}
                  onChange={e => update(key, parseFloat(e.target.value) || 0)}
                  step={cfg.step}
                  min={cfg.min}
                  max={cfg.max}
                  style={{
                    width: '100%',
                    padding: '8px 12px',
                    fontSize: '0.875rem',
                    background: 'var(--surface)',
                    border: '1px solid #E5E5E5',
                    color: 'var(--text)',
                    outline: 'none',
                  }}
                />
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
