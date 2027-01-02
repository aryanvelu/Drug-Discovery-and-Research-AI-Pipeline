"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Logo } from "./Logo";

/**
 * The header on every page: the wordmark, the three places there are to go, and the account
 * controls.
 *
 * `accountControls` is rendered by the layout, on the server, and passed in as a node: this is a
 * client component (it reads the current path to mark the active link), and Clerk's own account
 * components decide what to show from the request's session, which only the server knows.
 *
 * It is a client component only because the current section has to be marked, which needs the
 * pathname. `aria-current="page"` carries that for a screen reader; the underline carries it
 * visually — the colour change alone would not.
 *
 * The backend's reachability is NOT shown here. It belongs on the workbench, next to the button
 * that would use it, rather than as a permanent ornament in the chrome.
 *
 * **On a narrow screen the links move to a second row rather than disappearing.** They used to be
 * `hidden md:block` with nothing standing in for them, so below 768px this app had no navigation at
 * all: a visitor on a phone could reach `/examples` or `/about` only by editing the URL. `/examples`
 * is the one page an employer gets sent, and a link sent by message is opened on a phone more often
 * than not, so that was the most expensive 11 characters in the app.
 *
 * It is a second row and not a hamburger on purpose: three links fit, and a disclosure button would
 * add state, a focus trap, an escape handler and an aria-expanded contract to hide three words. The
 * row scrolls horizontally if a fourth link is ever added, so it degrades rather than wrapping into
 * the content.
 */

const LINKS: readonly { href: string; label: string }[] = [
  { href: "/", label: "Workbench" },
  { href: "/examples", label: "Examples" },
  { href: "/about", label: "How it works" },
];

export function SiteHeader({ accountControls }: { accountControls?: React.ReactNode }) {
  const pathname = usePathname();

  function active(href: string): boolean {
    return href === "/" ? pathname === "/" : pathname.startsWith(href);
  }

  /**
   * The link row, rendered twice at different widths — once in the bar, once beneath it. Written
   * once so the two can never drift apart, and so `aria-current` is decided in a single place.
   */
  function NavList({ compact }: { compact: boolean }) {
    return (
      <ul
        className={`m-0 flex list-none items-center p-0 ${
          compact ? "gap-1 overflow-x-auto" : "gap-1"
        }`}
      >
        {LINKS.map((link) => {
          const current = active(link.href);
          return (
            <li key={link.href} className={compact ? "shrink-0" : undefined}>
              <Link
                href={link.href}
                aria-current={current ? "page" : undefined}
                className={`inline-flex h-9 items-center rounded-lg px-3 text-sm font-medium whitespace-nowrap no-underline transition-colors ${
                  current
                    ? "bg-brand-50 text-brand-700 underline decoration-2 underline-offset-[6px]"
                    : "text-muted hover:bg-brand-50 hover:text-brand-700"
                }`}
              >
                {link.label}
              </Link>
            </li>
          );
        })}
      </ul>
    );
  }

  return (
    <header className="sticky top-0 z-30 border-b border-[color:var(--color-line)] bg-white/85 backdrop-blur-sm">
      <div className="mx-auto flex h-16 max-w-[84rem] items-center gap-6 px-5">
        <Link href="/" className="no-underline" aria-label="Evidence Engine, go to the workbench">
          <Logo />
        </Link>

        {/* The wide layout: links beside the wordmark. Hidden below 768px, where the row below
            carries them instead — the two are never both present, so a screen reader meets exactly
            one navigation landmark. */}
        <nav aria-label="Main" className="ml-2 hidden md:block">
          <NavList compact={false} />
        </nav>

        <div className="ml-auto flex items-center gap-3">
          <span className="pill hidden border-[color:var(--color-line-strong)] bg-page text-muted sm:inline-flex">
            Research use only
          </span>
          {accountControls}
        </div>
      </div>

      {/* The narrow layout. A hairline above it so it reads as part of the chrome rather than as the
          first thing on the page. */}
      <div className="border-t border-[color:var(--color-line)] md:hidden">
        <nav aria-label="Main" className="mx-auto max-w-[84rem] px-3 py-1.5">
          <NavList compact />
        </nav>
      </div>
    </header>
  );
}
