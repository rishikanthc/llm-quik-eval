import { useState } from 'react';
import type { Category, SamplingParams } from '../types';

interface Props {
  categories: Category[];
  params: SamplingParams;
  onChange: (params: SamplingParams) => void;
}

type ScalarSamplingKey = Exclude<keyof SamplingParams, 'category_output_budgets'>;

const PARAM_LABELS: Record<ScalarSamplingKey, { label: string; step: number; min: number; max: number }> = {
  temperature: { label: 'Temperature', step: 0.05, min: 0, max: 2 },
  top_p: { label: 'Top P', step: 0.05, min: 0, max: 1 },
  top_k: { label: 'Top K', step: 1, min: 0, max: 200 },
  min_p: { label: 'Min P', step: 0.01, min: 0, max: 1 },
  repeat_penalty: { label: 'Repeat Penalty', step: 0.05, min: 1, max: 2 },
  seed: { label: 'Seed', step: 1, min: -1, max: 999999 },
};

const BUDGET_INPUT = { step: 32, min: 32, max: 4096 };

export function SamplingConfig({ categories, params, onChange }: Props) {
  const [open, setOpen] = useState(false);

  const updateParam = (key: ScalarSamplingKey, val: number) => {
    onChange({ ...params, [key]: val });
  };

  const updateBudget = (categoryId: string, val: number) => {
    onChange({
      ...params,
      category_output_budgets: {
        ...params.category_output_budgets,
        [categoryId]: val,
      },
    });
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
        <div style={{ marginTop: 16 }}>
          <div style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))',
            gap: 20,
          }}>
            {(Object.keys(PARAM_LABELS) as ScalarSamplingKey[]).map(key => {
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
                    onChange={e => updateParam(key, parseFloat(e.target.value) || 0)}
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

          <div style={{ marginTop: 28 }}>
            <p style={{
              fontSize: '0.75rem',
              textTransform: 'uppercase',
              letterSpacing: '0.1em',
              color: 'var(--text-secondary)',
              marginBottom: 12,
            }}>
              Output Token Budgets
            </p>
            <div style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))',
              gap: 20,
            }}>
              {categories.map((category) => (
                <div key={category.id}>
                  <label style={{
                    display: 'block',
                    fontSize: '0.75rem',
                    color: 'var(--text-secondary)',
                    marginBottom: 4,
                  }}>
                    {category.name}
                  </label>
                  <input
                    type="number"
                    value={params.category_output_budgets[category.id] ?? 256}
                    onChange={e => updateBudget(category.id, parseFloat(e.target.value) || 0)}
                    step={BUDGET_INPUT.step}
                    min={BUDGET_INPUT.min}
                    max={BUDGET_INPUT.max}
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
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
