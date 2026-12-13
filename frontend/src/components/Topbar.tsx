import type { LiveStatusKind } from "../api/types";
import type { ThemeMode } from "../hooks/useTheme";

export interface TopbarProps {
  liveStatus: { kind: LiveStatusKind; label: string };
  pollMs: number;
  onPollMsChange: (ms: number) => void;
  onRefresh: () => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
}

const API_LINKS = [
  { href: "/api/cluster", label: "/api/cluster" },
  { href: "/api/shards", label: "/api/shards" },
  { href: "/api/ops/recent", label: "/api/ops/recent" },
  { href: "/api/sessions", label: "/api/sessions" },
  { href: "/api/events?max_events=1", label: "/api/events (SSE)" },
  { href: "/docs", label: "/docs (OpenAPI)" },
] as const;

export function Topbar({
  liveStatus,
  pollMs,
  onPollMsChange,
  onRefresh,
  theme,
  onToggleTheme,
}: TopbarProps) {
  const dotCls =
    liveStatus.kind === "paused"
      ? "bg-warn"
      : liveStatus.kind === "error"
        ? "bg-bad"
        : "live-pulse";

  return (
    <header className="sticky top-0 z-40 flex flex-wrap items-center gap-3 px-5 py-2.5 bg-bg/90 backdrop-blur-md border-b border-rule">
      <div className="inline-flex items-center gap-2.5 font-mono font-bold text-[15px] text-ink tracking-[-0.02em]">
        <span className="inline-block w-[11px] h-[11px] rounded-[3px] bg-hot" />
        <span>densor</span>
        <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-muted px-[7px] py-[2px] border border-rule rounded-full bg-panel">
          Debug Dashboard
        </span>
      </div>

      <div
        id="live-status"
        className="inline-flex items-center gap-1.5 font-mono text-xs tabular-nums whitespace-nowrap px-2.5 py-[3px] rounded-full border border-rule bg-bg-raised"
      >
        <span id="live-dot" className={`w-2 h-2 rounded-full ${dotCls}`} />
        <span id="live-text">{liveStatus.label}</span>
      </div>

      <div className="ml-auto flex flex-wrap items-center gap-2">
        <nav className="flex gap-1.5 flex-wrap mr-1" aria-label="JSON API endpoints">
          {API_LINKS.map((item) => (
            <a
              key={item.href}
              href={item.href}
              target="_blank"
              rel="noreferrer"
              className="font-mono text-[11px] text-muted px-[7px] py-[3px] border border-rule rounded-md bg-bg-raised hover:text-ink hover:border-rule-strong hover:no-underline"
            >
              {item.label}
            </a>
          ))}
        </nav>

        <label className="font-mono text-xs text-muted inline-flex items-center gap-1.5">
          Stream:
          <select
            id="poll-interval"
            aria-label="Stream interval"
            value={String(pollMs)}
            onChange={(e) => onPollMsChange(Number(e.target.value || 0))}
            className="font-sans text-ink bg-bg-raised border border-rule-strong rounded-[7px] px-2.5 py-[5px]"
          >
            <option value="1000">1.0s</option>
            <option value="1500">1.5s</option>
            <option value="3000">3.0s</option>
            <option value="5000">5.0s</option>
            <option value="0">Paused</option>
          </select>
        </label>

        <button
          type="button"
          id="btn-refresh"
          onClick={onRefresh}
          className="font-medium cursor-pointer inline-flex items-center gap-1.5 text-ink bg-bg-raised border border-rule-strong rounded-[7px] px-2.5 py-[5px] hover:bg-panel hover:border-ink-soft transition-colors"
        >
          Refresh
        </button>

        <button
          type="button"
          id="btn-theme"
          aria-label="Toggle light/dark theme"
          title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
          onClick={onToggleTheme}
          className="font-medium cursor-pointer inline-flex items-center gap-1.5 text-ink bg-bg-raised border border-rule-strong rounded-[7px] px-2.5 py-[5px] hover:bg-panel hover:border-ink-soft transition-colors"
        >
          Theme
        </button>
      </div>
    </header>
  );
}
