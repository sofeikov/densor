import type { ProbeRequest, ToastState } from "../api/types";

export interface ActionBarProps {
  enableProbe: boolean;
  toast: ToastState;
  onRunProbe: (action: ProbeRequest["action"], sizeMb?: number) => void;
  onRunGc: () => void;
}

const BTN_CLS =
  "font-medium cursor-pointer inline-flex items-center gap-1.5 text-ink bg-bg-raised border border-rule-strong rounded-[7px] px-2.5 py-[5px] hover:bg-panel hover:border-ink-soft transition-colors";

export function ActionBar({ enableProbe, toast, onRunProbe, onRunGc }: ActionBarProps) {
  const toastColor =
    toast.kind === "ok"
      ? "text-good bg-good-soft"
      : toast.kind === "err"
        ? "text-bad bg-bad-soft"
        : "text-muted bg-panel";

  return (
    <section
      className="flex flex-wrap items-center gap-2 px-3.5 py-2.5 bg-bg-raised border border-rule rounded-[10px] shadow-card"
      aria-label="Quick debug actions"
    >
      <span className="text-xs font-semibold text-muted uppercase tracking-[0.05em] mr-1">
        Live Controls
      </span>

      {enableProbe && (
        <>
          <button
            type="button"
            id="btn-probe-16"
            className={BTN_CLS}
            onClick={() => onRunProbe("alloc", 16)}
          >
            + Alloc 16 MiB
          </button>
          <button
            type="button"
            id="btn-probe-64"
            className={BTN_CLS}
            onClick={() => onRunProbe("alloc", 64)}
          >
            + Alloc 64 MiB
          </button>
          <button
            type="button"
            id="btn-probe-native"
            className={BTN_CLS}
            onClick={() => onRunProbe("native_op", 16)}
          >
            Native MatMul + ReLU
          </button>
          <button
            type="button"
            id="btn-probe-fallback"
            className={BTN_CLS}
            onClick={() => onRunProbe("fallback_op", 16)}
          >
            Trigger CPU Fallback
          </button>
        </>
      )}

      <button
        type="button"
        id="btn-gc-top"
        onClick={onRunGc}
        className="font-medium cursor-pointer inline-flex items-center gap-1.5 rounded-[7px] px-2.5 py-[5px] border bg-bad-soft border-bad/40 text-bad hover:brightness-95 transition-colors"
      >
        Trigger GC &amp; Empty Cache
      </button>

      <span className="flex-1" />

      <span
        id="action-toast"
        className={`font-mono text-xs px-2 py-[3px] rounded-md max-w-[460px] truncate ${toastColor}`}
      >
        {toast.message}
      </span>
    </section>
  );
}
