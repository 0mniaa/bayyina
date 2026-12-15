"use client";

import Link from "next/link";
import { useEffect, useRef } from "react";
import { usePathname } from "next/navigation";
import { useLang } from "@/components/lang";

// One icon per destination, drawn here so the sidebar has no icon dependency.
function Icon({ name }: { name: string }) {
  const common = { width: 18, height: 18, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.7, strokeLinecap: "round" as const, strokeLinejoin: "round" as const };
  switch (name) {
    case "dashboard":
      return <svg {...common}><rect x="3" y="3" width="8" height="8" rx="2" /><rect x="13" y="3" width="8" height="5" rx="2" /><rect x="13" y="10" width="8" height="11" rx="2" /><rect x="3" y="13" width="8" height="8" rx="2" /></svg>;
    case "chat":
      return <svg {...common}><path d="M21 12a8 8 0 0 1-8 8H8l-4 3v-4.5A8 8 0 0 1 13 4a8 8 0 0 1 8 8Z" /></svg>;
    case "documents":
      return <svg {...common}><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8Z" /><path d="M14 3v5h5" /><path d="M9 13h6M9 17h4" /></svg>;
    case "sources":
      return <svg {...common}><circle cx="11" cy="11" r="7" /><path d="m20 20-3.5-3.5" /></svg>;
    case "workflow":
      return <svg {...common}><rect x="3" y="3" width="7" height="5" rx="1.5" /><rect x="14" y="16" width="7" height="5" rx="1.5" /><path d="M6.5 8v5a3 3 0 0 0 3 3H14" /></svg>;
    case "evaluation":
      return <svg {...common}><path d="M4 20V10M10 20V4M16 20v-7M22 20H2" /></svg>;
    default:
      return <svg {...common}><circle cx="12" cy="12" r="3" /><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.9l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-2.9 1.2 2 2 0 1 1-4 0 1.7 1.7 0 0 0-2.9-1.2l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1A1.7 1.7 0 0 0 3 15a2 2 0 1 1 0-4 1.7 1.7 0 0 0 1.5-2.9l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1A1.7 1.7 0 0 0 10 4a2 2 0 1 1 4 0 1.7 1.7 0 0 0 2.9 1.2l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1A1.7 1.7 0 0 0 21 11a2 2 0 1 1 0 4Z" /></svg>;
  }
}

export function Shell({ children }: { children: React.ReactNode }) {
  const { t, lang, toggle } = useLang();
  const pathname = usePathname();
  const activeRef = useRef<HTMLAnchorElement | null>(null);

  // the horizontal bar on small screens must show the current page, not start where it likes
  useEffect(() => {
    activeRef.current?.scrollIntoView({ inline: "center", block: "nearest" });
  }, [pathname]);
  const links = [
    { href: "/dashboard", label: t.dashboard, icon: "dashboard" },
    { href: "/", label: t.chat, icon: "chat" },
    { href: "/documents", label: t.documents, icon: "documents" },
    { href: "/sources", label: t.sources, icon: "sources" },
    { href: "/workflow", label: t.workflow, icon: "workflow" },
    { href: "/evaluation", label: t.evaluation, icon: "evaluation" },
    { href: "/settings", label: t.settings, icon: "settings" },
  ];

  // The sidebar is the first flex child, so it sits on the right in RTL and the left in LTR
  // with no direction-specific class anywhere. Same for the language switch at its foot.
  const item = (link: (typeof links)[number], compact = false) => {
    const active = pathname === link.href;
    return (
      <Link
        key={link.href}
        href={link.href}
        ref={compact && active ? activeRef : undefined}
        aria-current={active ? "page" : undefined}
        className={`flex items-center gap-2.5 rounded-xl px-3 py-2 text-sm transition-colors ${
          active
            ? "bg-[var(--accent-soft)] font-medium text-[var(--accent)]"
            : "text-[var(--muted)] hover:bg-[var(--bg)] hover:text-[var(--text)]"
        } ${compact ? "whitespace-nowrap" : ""}`}
      >
        <Icon name={link.icon} />
        <span>{link.label}</span>
      </Link>
    );
  };

  return (
    <div className="min-h-screen overflow-x-clip lg:grid lg:grid-cols-[220px_minmax(0,1fr)]">
      <aside className="sticky top-0 hidden h-screen flex-col border-e border-[var(--line)] bg-[var(--panel)] px-3 py-5 lg:flex">
        <div className="mb-7 flex items-center gap-2.5 px-2">
          <span className="grid h-8 w-8 place-items-center rounded-lg bg-[var(--accent)] text-sm font-semibold text-[var(--accent-text)]">
            {lang === "ar" ? "ب" : "B"}
          </span>
          <span className="leading-tight">
            <span className="block text-sm font-semibold">{t.app}</span>
            <span className="block truncate text-[10px] text-[var(--muted)]">{t.tagline}</span>
          </span>
        </div>

        <nav className="flex flex-1 flex-col gap-1">{links.map((link) => item(link))}</nav>

        <div className="mt-4 border-t border-[var(--line)] pt-3">
          {/* No sign-out: this build has no accounts. The language switch is the one
              account-less control that belongs at the foot of the sidebar. */}
          <button
            onClick={toggle}
            className="flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-sm text-[var(--muted)] hover:bg-[var(--bg)] hover:text-[var(--text)]"
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
              <circle cx="12" cy="12" r="9" /><path d="M3 12h18M12 3c2.5 2.5 2.5 15 0 18M12 3c-2.5 2.5-2.5 15 0 18" />
            </svg>
            <span>{t.lang}</span>
          </button>
        </div>
      </aside>

      <div className="min-w-0 w-full">
        {/* below lg the sidebar becomes a single scrollable bar, same items, same order */}
        <header className="sticky top-0 z-10 border-b border-[var(--line)] bg-[var(--panel)]/95 backdrop-blur lg:hidden">
          <div className="flex items-center justify-between gap-3 px-4 py-3">
            <span className="flex items-center gap-2">
              <span className="grid h-7 w-7 place-items-center rounded-lg bg-[var(--accent)] text-xs font-semibold text-[var(--accent-text)]">
                {lang === "ar" ? "ب" : "B"}
              </span>
              <span className="text-sm font-semibold">{t.app}</span>
            </span>
            <button onClick={toggle} className="rounded-lg border border-[var(--line)] px-2.5 py-1 text-xs text-[var(--muted)]">
              {t.lang}
            </button>
          </div>
          <nav className="flex w-full flex-wrap gap-1 px-2 pb-2">{links.map((link) => item(link, true))}</nav>
        </header>

        <main className="mx-auto w-full max-w-6xl px-4 py-6 lg:px-8 lg:py-8">{children}</main>
      </div>
    </div>
  );
}
