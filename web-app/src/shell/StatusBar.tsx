import { useCallback, useEffect, useState } from 'react';
import { useAppSelector, type AppState, type CommandRow, type DiskStatus } from '../store';
import AuditDrawer from '../rail/AuditDrawer';

type Tone = 'fresh' | 'aging' | 'stale';

interface Link {
  tone: Tone;
  text: string | null;
  fps: string;
}

function linkView(
  connection: AppState['connection'],
  publisher: AppState['publisher'],
  fps: number | null,
): Link {
  if (connection === 'connecting') {
    return { tone: 'aging', text: 'connecting to companion…', fps: '—' };
  }
  if (connection !== 'open') {
    return { tone: 'stale', text: 'companion unreachable — retrying…', fps: '—' };
  }
  if (publisher === 'unknown') {
    return { tone: 'aging', text: 'waiting for publisher status…', fps: '—' };
  }
  if (publisher === 'connected') {
    return { tone: 'fresh', text: null, fps: fps === null ? '—' : fps.toFixed(1) };
  }
  return { tone: 'aging', text: 'publisher disconnected — reconnecting…', fps: '—' };
}

function outcome(row: CommandRow): string {
  switch (row.status) {
    case 'queued':
      return 'queued';
    case 'executing':
      return 'executing…';
    case 'done':
      return row.ms == null ? 'done' : `done · ${Math.round(row.ms)} ms`;
    case 'rejected':
      return `rejected — ${row.reason ?? 'no reason given'}`;
    default:
      return `error — ${row.reason ?? 'outcome unknown'}`;
  }
}

function lastEventText(row: CommandRow | null): string {
  if (!row) return 'nothing has been commanded this session';
  return `${row.actor.holder} · ${row.kind} — ${outcome(row)}`;
}

const BYTE_UNITS = ['B', 'kB', 'MB', 'GB', 'TB', 'PB'];

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '—';
  let value = bytes;
  let unit = 0;
  while (value >= 1000 && unit < BYTE_UNITS.length - 1) {
    value /= 1000;
    unit += 1;
  }
  const rounded = unit === 0 || value >= 100 ? Math.round(value) : Number(value.toFixed(1));
  return `${rounded} ${BYTE_UNITS[unit]}`;
}

function diskText(disk: DiskStatus | null): string {
  return disk === null ? '—' : formatBytes(disk.freeBytes);
}

function diskTitle(disk: DiskStatus | null): string {
  if (disk === null) return 'Free space where runs are written';
  return `${formatBytes(disk.freeBytes)} free of ${formatBytes(disk.totalBytes)} on ${disk.path}`;
}

function useClock(): string {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const id = window.setInterval(() => setNow(new Date()), 1000);
    return () => window.clearInterval(id);
  }, []);
  const pad = (n: number) => n.toString().padStart(2, '0');
  return `${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`;
}

export default function StatusBar() {
  const connection = useAppSelector((s) => s.connection);
  const publisher = useAppSelector((s) => s.publisher);
  const fps = useAppSelector((s) => s.fps);
  const lastCommand = useAppSelector((s) => s.commands[s.commands.length - 1] ?? null);
  const disk = useAppSelector((s) => s.disk);
  const link = linkView(connection, publisher, fps);
  const clock = useClock();
  const [logOpen, setLogOpen] = useState(false);
  const closeLog = useCallback(() => setLogOpen(false), []);

  return (
    <footer className="statusbar">
      {logOpen && <AuditDrawer onClose={closeLog} />}
      <span className={`statusbar__dot statusbar__dot--${link.tone}`} />
      <span className="statusbar__clock mono">{clock}</span>
      <button
        type="button"
        className="statusbar__event"
        title="Open the full command log"
        aria-expanded={logOpen}
        onClick={() => setLogOpen((v) => !v)}
      >
        <span role="status" aria-live="polite">
          {link.text ?? lastEventText(lastCommand)}
        </span>
      </button>
      <span className="statusbar__spacer" />
      <span className="statusbar__metrics mono">
        <span title={diskTitle(disk)}>{diskText(disk)} free</span>
        {/* The dash is a placeholder, not a measured zero: nothing in ws.ts
            times a round trip yet. */}
        <span title="Round-trip time to the companion">ws — ms</span>
        <span title="Frames arriving from the kernel publisher">{link.fps} fps</span>
      </span>
    </footer>
  );
}
