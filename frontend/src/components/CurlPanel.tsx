export interface CurlPanelProps {
  onCopy: (cmd: string) => void;
}

export function CurlPanel({ onCopy }: CurlPanelProps) {
  const origin = typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:7700";
  const commands = [
    `curl -s ${origin}/api/cluster | jq .`,
    `curl -s ${origin}/api/shards | jq .`,
    `curl -s '${origin}/api/ops/recent?limit=50' | jq .`,
    `curl -s ${origin}/api/sessions | jq .`,
    `curl -sN '${origin}/api/events?max_events=3'`,
    `curl -s -X POST ${origin}/api/gc | jq .`,
  ];

  return (
    <section
      className="bg-bg-raised border border-rule rounded-xl shadow-card overflow-hidden"
      aria-labelledby="heading-curl"
    >
      <div className="flex flex-wrap items-center gap-2.5 px-4 py-3 border-b border-rule bg-panel/55">
        <h2 id="heading-curl" className="m-0 text-[15px] font-bold tracking-[-0.01em]">
          Agent / CLI JSON &amp; SSE Endpoints
        </h2>
        <span className="font-mono text-xs text-muted">
          Structured JSON &amp; Server-Sent Events for scripts, agents, and curl
        </span>
      </div>
      <div className="px-4 py-3.5">
        <div id="curl-box" className="flex flex-wrap gap-2">
          {commands.map((cmd) => (
            <div
              key={cmd}
              className="inline-flex items-center gap-2 font-mono text-xs px-2.5 py-1.5 rounded-[7px] bg-code-bg border border-rule"
            >
              <code>{cmd}</code>
              <button
                type="button"
                onClick={() => onCopy(cmd)}
                className="text-[11px] px-[7px] py-[2px] font-medium cursor-pointer inline-flex items-center text-ink bg-bg-raised border border-rule-strong rounded-[5px] hover:bg-panel hover:border-ink-soft transition-colors"
              >
                Copy
              </button>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
