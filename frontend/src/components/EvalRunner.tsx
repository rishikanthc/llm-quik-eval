import { useRef, useEffect } from 'react';
import { LiveStats } from './LiveStats';

interface Props {
  currentCategory: string;
  currentTask: string;
  currentTaskIndex: number;
  totalTasks: number;
  completedTasks: number;
  streamOutput: string;
  tokensPerSec: number;
  latencyMs: number;
  tokensGenerated: number;
  elapsed: number;
  categoryProgress: Record<string, { done: number; total: number; skipped: number; score?: number }>;
  onSkip: () => void;
  onCancel: () => void;
}

export function EvalRunner({
  currentCategory, currentTask, currentTaskIndex, totalTasks, completedTasks,
  streamOutput, tokensPerSec, latencyMs, tokensGenerated, elapsed,
  categoryProgress, onSkip, onCancel,
}: Props) {
  const outputRef = useRef<HTMLPreElement>(null);

  useEffect(() => {
    if (outputRef.current) {
      outputRef.current.scrollTop = outputRef.current.scrollHeight;
    }
  }, [streamOutput]);

  const pct = totalTasks > 0 ? (completedTasks / totalTasks) * 100 : 0;

  return (
    <div style={{ maxWidth: 800, margin: '0 auto' }}>
      {/* Progress bar */}
      <div style={{ marginBottom: 32 }}>
        <div style={{
          display: 'flex',
          justifyContent: 'space-between',
          fontSize: '0.75rem',
          color: 'var(--text-secondary)',
          marginBottom: 8,
        }}>
          <span>{completedTasks} / {totalTasks} tasks</span>
          <span>{pct.toFixed(0)}%</span>
        </div>
        <div style={{ height: 2, background: '#F0F0EF' }}>
          <div style={{
            height: '100%',
            width: `${pct}%`,
            background: 'var(--accent)',
            transition: 'width 0.3s ease',
          }} />
        </div>
      </div>

      {/* Current task */}
      <div style={{ marginBottom: 24 }}>
        <p style={{
          fontSize: '0.75rem',
          textTransform: 'uppercase',
          letterSpacing: '0.1em',
          color: 'var(--text-secondary)',
          marginBottom: 4,
        }}>
          {currentCategory.replace(/_/g, ' ')}
        </p>
        <p style={{ fontSize: '1.125rem', marginBottom: 6 }}>{currentTask}</p>
        <p style={{ fontSize: '0.8125rem', color: 'var(--text-secondary)' }}>
          Task {currentTaskIndex + 1} of {categoryProgress[currentCategory]?.total ?? 0} in this category
        </p>
      </div>

      {/* Category progress */}
      <div style={{
        display: 'flex',
        flexWrap: 'wrap',
        gap: 16,
        marginBottom: 24,
        fontSize: '0.8125rem',
      }}>
        {Object.entries(categoryProgress).map(([cat, prog]) => (
          <span key={cat} style={{
            color: prog.score !== undefined ? 'var(--success)' : 'var(--text-secondary)',
          }}>
            {prog.score !== undefined ? '\u2713' : '\u00b7'} {cat.replace(/_/g, ' ')} {prog.done}/{prog.total}
            {prog.skipped > 0 && `, ${prog.skipped} skipped`}
            {prog.score !== undefined && `, ${(prog.score * 100).toFixed(0)}%`}
          </span>
        ))}
      </div>

      {/* Live stats + controls */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 16 }}>
        <LiveStats
          tokensPerSec={tokensPerSec}
          latencyMs={latencyMs}
          tokensGenerated={tokensGenerated}
          elapsed={elapsed}
        />
        <div style={{ display: 'flex', gap: 12, flexShrink: 0 }}>
          <button
            onClick={onSkip}
            style={{
              padding: '8px 24px',
              fontSize: '0.875rem',
              color: 'var(--warning)',
              border: '1px solid var(--warning)',
            }}
          >
            Skip
          </button>
          <button
            onClick={onCancel}
            style={{
              padding: '8px 24px',
              fontSize: '0.875rem',
              color: 'var(--error)',
              border: '1px solid var(--error)',
              flexShrink: 0,
            }}
          >
            Cancel
          </button>
        </div>
      </div>

      {/* Streaming output — nothing below this */}
      <pre ref={outputRef} style={{
        padding: 24,
        background: 'var(--surface)',
        fontSize: '0.875rem',
        fontFamily: 'ui-monospace, monospace',
        lineHeight: 1.7,
        maxHeight: 300,
        overflow: 'auto',
        whiteSpace: 'pre-wrap',
        wordBreak: 'break-word',
      }}>
        {streamOutput || <span style={{ color: 'var(--text-secondary)' }}>Waiting for response...</span>}
      </pre>
    </div>
  );
}
