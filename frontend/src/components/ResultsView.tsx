import { useState } from 'react';
import { RadarChart, PolarGrid, PolarAngleAxis, Radar, ResponsiveContainer } from 'recharts';
import { TaskDetail } from './TaskDetail';
import type { EvalResult } from '../types';

interface Props {
  result: EvalResult;
  onReset: () => void;
}

const CATEGORY_LABELS: Record<string, string> = {
  structured_output: 'Structured Output',
  information_extraction: 'Info Extraction',
  instruction_following: 'Instruction Following',
  arithmetic: 'Arithmetic',
  code_generation: 'Code Generation',
  table_query: 'Table Query',
  retrieval: 'Retrieval',
  tool_selection: 'Tool Selection',
  formatting: 'Formatting',
};

export function ResultsView({ result, onReset }: Props) {
  const [expandedCat, setExpandedCat] = useState<string | null>(null);

  const radarData = result.category_results.map(cr => ({
    category: CATEGORY_LABELS[cr.category] || cr.category,
    score: Math.round(cr.score * 100),
  }));

  const exportJson = () => {
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `quik-eval-${result.model}-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div style={{ maxWidth: 900, margin: '0 auto' }}>
      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 48 }}>
        <div>
          <h2 style={{ fontSize: '1.5rem', fontWeight: 400 }}>{result.model}</h2>
          <p style={{
            fontSize: '2.5rem', fontWeight: 300, fontFamily: 'ui-monospace, monospace',
            color: result.overall_score >= 0.7 ? 'var(--success)' : result.overall_score >= 0.4 ? 'var(--warning)' : 'var(--error)',
          }}>
            {(result.overall_score * 100).toFixed(1)}%
          </p>
        </div>
        <div style={{ display: 'flex', gap: 16 }}>
          <button onClick={exportJson} style={{
            padding: '8px 20px', fontSize: '0.875rem', color: 'var(--text-secondary)', border: '1px solid #E5E5E5',
          }}>Export JSON</button>
          <button onClick={onReset} style={{
            padding: '8px 20px', fontSize: '0.875rem', color: 'var(--accent)', border: '1px solid var(--accent)',
          }}>New Eval</button>
        </div>
      </div>

      {/* Radar chart */}
      <div style={{ height: 350, marginBottom: 48 }}>
        <ResponsiveContainer>
          <RadarChart data={radarData}>
            <PolarGrid stroke="#F0F0EF" />
            <PolarAngleAxis dataKey="category" tick={{ fontSize: 11, fill: '#6B7280' }} />
            <Radar dataKey="score" fill="var(--accent)" fillOpacity={0.15} stroke="var(--accent)" strokeWidth={1.5} />
          </RadarChart>
        </ResponsiveContainer>
      </div>

      {/* Category cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))', gap: 24 }}>
        {result.category_results.map(cr => {
          const skippedCount = cr.task_results.filter(tr => tr.skipped).length;
          const scoredCount = cr.task_results.length - skippedCount;

          return (
          <div key={cr.category}>
            <button
              onClick={() => setExpandedCat(expandedCat === cr.category ? null : cr.category)}
              style={{
                display: 'block', width: '100%', textAlign: 'left', padding: 24,
                background: 'var(--surface)',
              }}
            >
              <p style={{
                fontSize: '0.6875rem', textTransform: 'uppercase', letterSpacing: '0.1em',
                color: 'var(--text-secondary)', marginBottom: 8,
              }}>
                {CATEGORY_LABELS[cr.category] || cr.category}
              </p>
              <p style={{
                fontSize: '1.5rem', fontWeight: 300, fontFamily: 'ui-monospace, monospace',
                color: cr.score >= 0.8 ? 'var(--success)' : cr.score >= 0.5 ? 'var(--warning)' : 'var(--error)',
              }}>
                {(cr.score * 100).toFixed(0)}%
              </p>
              <p style={{ marginTop: 8, fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                {scoredCount} scored
                {skippedCount > 0 && `, ${skippedCount} skipped`}
              </p>
            </button>
          </div>
          );
        })}
      </div>

      {/* Expanded category detail */}
      {expandedCat && (
        <div style={{ marginTop: 48 }}>
          <h3 style={{ fontSize: '1rem', fontWeight: 400, marginBottom: 16 }}>
            {CATEGORY_LABELS[expandedCat] || expandedCat}
          </h3>
          {result.category_results
            .find(cr => cr.category === expandedCat)
            ?.task_results.map(tr => (
              <TaskDetail key={tr.task_index} result={tr} />
            ))}
        </div>
      )}
    </div>
  );
}
