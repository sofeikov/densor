import type { ReactNode } from "react";

export type BadgeVariant = "cuda" | "mps" | "cpu" | "degraded" | "offline" | "hot" | "warn";

const VARIANT_CLASSES: Record<BadgeVariant, string> = {
  cuda: "bg-good-soft text-good border-good/30",
  mps: "bg-np-soft text-np border-np/30",
  cpu: "bg-cc-soft text-cc border-cc/30",
  degraded: "bg-warn-soft text-warn border-warn/40",
  offline: "bg-bad-soft text-bad border-bad/30",
  hot: "bg-hot-soft text-hot border-hot/30",
  warn: "bg-warn-soft text-warn border-warn/30",
};

export interface BadgeProps {
  variant: BadgeVariant;
  children: ReactNode;
}

export function Badge({ variant, children }: BadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1 font-mono text-[11px] font-semibold px-[7px] py-[2px] rounded-[5px] border whitespace-nowrap ${VARIANT_CLASSES[variant]}`}
    >
      {children}
    </span>
  );
}

export function backendBadgeVariant(
  backend: string | null | undefined,
  offline = false,
  degraded = false,
): BadgeVariant {
  if (degraded) return "degraded";
  if (offline) return "offline";
  const b = String(backend ?? "cpu").toLowerCase();
  if (b === "cuda") return "cuda";
  if (b === "mps") return "mps";
  return "cpu";
}
