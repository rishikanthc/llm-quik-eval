interface Props {
  tokensPerSec: number;
  latencyMs: number;
  tokensGenerated: number;
  elapsed: number; // seconds
}

export function LiveStats({ tokensPerSec, latencyMs, tokensGenerated, elapsed }: Props) {
  const fmt = (n: number) => n.toFixed(1);
  const fmtTime = (s: number) => {
    const m = Math.floor(s / 60);
    const sec = Math.floor(s % 60);
    return m > 0 ? `${m}m ${sec}s` : `${sec}s`;
  };

  return (
    <div style={{
      display: 'flex',
      gap: 32,
      padding: '12px 0',
      fontSize: '0.8125rem',
      fontFamily: 'ui-monospace, monospace',
      color: 'var(--text-secondary)',
      borderTop: '1px solid #F0F0EF',
      borderBottom: '1px solid #F0F0EF',
    }}>
      <span>{fmt(tokensPerSec)} tok/s</span>
      <span>{fmt(latencyMs)} ms</span>
      <span>{tokensGenerated} tokens</span>
      <span>{fmtTime(elapsed)}</span>
    </div>
  );
}
