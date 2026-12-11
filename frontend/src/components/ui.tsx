import Link from "next/link";
import type { ReactNode } from "react";
import type { JobState, MatchStatus } from "@/lib/types";

export function PageHeader({ title, description, actions }: { title: string; description?: string; actions?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-xl font-semibold text-navy-900">{title}</h1>
        {description && <p className="mt-1 max-w-3xl text-sm text-ink-muted">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap gap-2">{actions}</div>}
    </div>
  );
}

export function Section({ title, children, aside }: { title: string; children: ReactNode; aside?: ReactNode }) {
  return (
    <section className="mb-6 rounded-md border border-line bg-white">
      <div className="flex items-center justify-between border-b border-line px-4 py-2.5">
        <h2 className="text-sm font-semibold text-navy-800">{title}</h2>
        {aside}
      </div>
      <div className="p-4">{children}</div>
    </section>
  );
}

const STATUS_STYLES: Record<string, string> = {
  Matched: "bg-green-soft text-green-ok border-green-ok/30",
  "Needs Verification": "bg-amber-soft text-amber-warn border-amber-warn/30",
  Unmatched: "bg-red-soft text-red-bad border-red-bad/30",
  "No Strip": "bg-slate-100 text-ink-muted border-line",
  completed: "bg-green-soft text-green-ok border-green-ok/30",
  running: "bg-blue-soft text-blue-muted border-blue-muted/30",
  queued: "bg-blue-soft text-blue-muted border-blue-muted/30",
  failed: "bg-red-soft text-red-bad border-red-bad/30",
};

export function StatusBadge({ status }: { status: MatchStatus | JobState | "No Strip" | string }) {
  const label = status.charAt(0).toUpperCase() + status.slice(1);
  return (
    <span
      className={`inline-flex items-center whitespace-nowrap rounded border px-2 py-0.5 text-xs font-medium ${
        STATUS_STYLES[status] ?? "border-line bg-slate-50 text-ink-muted"
      }`}
    >
      {label}
    </span>
  );
}

export function Alert({ tone = "info", children }: { tone?: "info" | "warning" | "error" | "success"; children: ReactNode }) {
  const styles = {
    info: "border-blue-muted/30 bg-blue-soft text-navy-800",
    warning: "border-amber-warn/30 bg-amber-soft text-amber-warn",
    error: "border-red-bad/30 bg-red-soft text-red-bad",
    success: "border-green-ok/30 bg-green-soft text-green-ok",
  }[tone];
  return <div className={`mb-4 rounded-md border px-4 py-3 text-sm ${styles}`}>{children}</div>;
}

export function ButtonLink({ href, children, variant = "primary" }: { href: string; children: ReactNode; variant?: "primary" | "secondary" }) {
  return (
    <Link href={href} className={buttonClass(variant)}>
      {children}
    </Link>
  );
}

export function buttonClass(variant: "primary" | "secondary" = "primary") {
  return variant === "primary"
    ? "inline-flex items-center rounded-md bg-navy-800 px-4 py-2 text-sm font-medium text-white hover:bg-navy-700 disabled:cursor-not-allowed disabled:opacity-50"
    : "inline-flex items-center rounded-md border border-line bg-white px-4 py-2 text-sm font-medium text-navy-800 hover:bg-blue-soft disabled:cursor-not-allowed disabled:opacity-50";
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="rounded-md border border-line bg-white px-4 py-3">
      <div className="text-xs uppercase tracking-wide text-ink-muted">{label}</div>
      <div className="mt-1 text-2xl font-semibold text-navy-900 tabular-nums">{value}</div>
      {hint && <div className="mt-0.5 text-xs text-ink-muted">{hint}</div>}
    </div>
  );
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-md border border-dashed border-line bg-white px-6 py-10 text-center">
      <p className="text-sm font-medium text-navy-800">{title}</p>
      {children && <div className="mt-2 text-sm text-ink-muted">{children}</div>}
    </div>
  );
}

export function Spinner() {
  return (
    <span
      aria-hidden
      className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-blue-muted/30 border-t-blue-muted"
    />
  );
}

export function Th({ children, className = "" }: { children?: ReactNode; className?: string }) {
  return <th className={`px-3 py-2 text-left text-xs font-semibold uppercase tracking-wide text-ink-muted ${className}`}>{children}</th>;
}

export function Td({ children, className = "" }: { children?: ReactNode; className?: string }) {
  return <td className={`px-3 py-2.5 align-top text-sm ${className}`}>{children}</td>;
}
