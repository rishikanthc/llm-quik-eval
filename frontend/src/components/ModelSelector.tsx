import { useState, useEffect } from 'react';
import type { Model } from '../types';

interface Props {
  value: string;
  onChange: (modelId: string) => void;
}

export function ModelSelector({ value, onChange }: Props) {
  const [models, setModels] = useState<Model[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    fetch('/api/models')
      .then(r => r.json())
      .then(data => {
        setModels(data.models || []);
        if (data.models?.length && !value) {
          onChange(data.models[0].id);
        }
      })
      .catch(_e => setError('Failed to load models'))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <p style={{ color: 'var(--text-secondary)' }}>Loading models...</p>;
  if (error) return <p style={{ color: 'var(--error)' }}>{error}</p>;

  return (
    <div>
      <label style={{
        display: 'block',
        fontSize: '0.75rem',
        textTransform: 'uppercase' as const,
        letterSpacing: '0.1em',
        color: 'var(--text-secondary)',
        marginBottom: 8,
      }}>Model</label>
      <select
        value={value}
        onChange={e => onChange(e.target.value)}
        style={{
          width: '100%',
          padding: '12px 16px',
          fontSize: '1rem',
          background: 'var(--surface)',
          border: '1px solid #E5E5E5',
          color: 'var(--text)',
          appearance: 'none',
          outline: 'none',
        }}
      >
        {models.map(m => (
          <option key={m.id} value={m.id}>{m.id}</option>
        ))}
      </select>
    </div>
  );
}
