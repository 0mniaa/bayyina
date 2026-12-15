import type { ReactNode } from "react";

export function Card({ children, className = "" }: { children: ReactNode; className?: string }) {
  return (
    <div className={`rounded-xl border border-[var(--line)] bg-[var(--panel)] p-5 shadow-[var(--shadow)] ${className}`}>
      {children}
    </div>
  );
}

export function Badge({ children, tone = "neutral" }: { children: ReactNode; tone?: "neutral" | "good" | "warn" | "bad" | "accent" }) {
  const tones: Record<string, string> = {
    neutral: "bg-[var(--bg)] text-[var(--muted)] border-transparent",
    accent: "bg-[var(--accent-soft)] text-[var(--accent)] border-transparent",
    good: "bg-[var(--good-soft)] text-[var(--good)] border-transparent",
    warn: "bg-[var(--warn-soft)] text-[var(--warn)] border-transparent",
    bad: "bg-[var(--bad-soft)] text-[var(--bad)] border-transparent",
  };
  return (
    <span className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium ${tones[tone]}`}>
      {children}
    </span>
  );
}

export function Button({
  children,
  onClick,
  disabled,
  type = "button",
  variant = "primary",
}: {
  children: ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  type?: "button" | "submit";
  variant?: "primary" | "ghost";
}) {
  const styles =
    variant === "primary"
      ? "bg-[var(--accent)] text-[var(--accent-text)] hover:opacity-92"
      : "border border-[var(--line-strong)] bg-[var(--panel)] text-[var(--text)] hover:bg-[var(--bg)]";
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      className={`inline-flex items-center justify-center gap-2 rounded-lg px-4 py-2 text-sm font-medium disabled:opacity-40 ${styles}`}
    >
      {children}
    </button>
  );
}

/** Page title block: breadcrumb, heading, one-line description, primary action on the far end. */
export function PageHeader({
  title,
  description,
  breadcrumb,
  action,
}: {
  title: string;
  description?: string;
  breadcrumb?: string[];
  action?: ReactNode;
}) {
  return (
    <div className="mb-6">
      {breadcrumb?.length ? (
        <div className="mb-2 flex items-center gap-1.5 text-xs text-[var(--muted)]">
          {breadcrumb.map((crumb, index) => (
            <span key={crumb} className="flex items-center gap-1.5">
              {index > 0 ? <span aria-hidden>/</span> : null}
              <span className={index === breadcrumb.length - 1 ? "text-[var(--text)]" : ""}>{crumb}</span>
            </span>
          ))}
        </div>
      ) : null}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
          {description ? <p className="mt-1 text-sm text-[var(--muted)]">{description}</p> : null}
        </div>
        {action}
      </div>
    </div>
  );
}

/** A stat card: soft tinted icon circle, big number, label, optional footnote. */
export function Stat({
  icon,
  value,
  label,
  note,
}: {
  icon: ReactNode;
  value: ReactNode;
  label: string;
  note?: string;
}) {
  return (
    <Card className="flex items-start gap-3 p-4">
      <span className="grid h-10 w-10 shrink-0 place-items-center rounded-full bg-[var(--accent-soft)] text-[var(--accent)]">
        {icon}
      </span>
      <span className="min-w-0">
        <span className="block text-2xl font-semibold leading-8" dir="ltr">{value}</span>
        <span className="block text-xs text-[var(--muted)]">{label}</span>
        {note ? <span className="mt-0.5 block text-[11px] text-[var(--muted)]">{note}</span> : null}
      </span>
    </Card>
  );
}

export function Skeleton({ lines = 3 }: { lines?: number }) {
  return (
    <div className="space-y-2" aria-busy="true">
      {Array.from({ length: lines }).map((_, index) => (
        <div key={index} className="h-4 animate-pulse rounded bg-[var(--line)]" />
      ))}
    </div>
  );
}

export function ErrorNote({ message }: { message: string }) {
  return (
    <div className="rounded-lg border border-[var(--bad-soft)] bg-[var(--bad-soft)] p-3 text-sm text-[var(--bad)]" dir="auto">
      {message}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return (
    <div className="rounded-lg border border-dashed border-[var(--line-strong)] p-6 text-center text-sm text-[var(--muted)]">
      {children}
    </div>
  );
}

export function Row({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-4 border-b border-[var(--line)] py-2 last:border-0">
      <span className="text-xs text-[var(--muted)]">{label}</span>
      <span className="text-sm">{value}</span>
    </div>
  );
}

/** Section heading inside a page: small caps-ish label plus optional action. */
export function SectionTitle({ children, action }: { children: ReactNode; action?: ReactNode }) {
  return (
    <div className="mb-3 flex items-center justify-between gap-3">
      <h2 className="text-sm font-semibold">{children}</h2>
      {action}
    </div>
  );
}
