"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Logo } from "./Logo";
import { SignOutButton } from "../SignOutButton";

/**
 * The header on every page: the wordmark, the three places there are to go, and sign-out.
 *
 * It is a client component only because the current section has to be marked, which needs the
 * pathname. `aria-current="page"` carries that for a screen reader; the underline carries it
 * visually — the colour change alone would not.
 *
 * The backend's reachability is NOT shown here. It belongs on the workbench, next to the button
 * that would use it, rather than as a permanent ornament in the chrome.
 */

const LINKS: readonly { href: string; label: string }[] = [
  { href: "/", label: "Workbench" },
  { href: "/examples", label: "Examples" },
  { href: "/about", label: "How it works" },
];

export function SiteHeader({ signedIn }: { signedIn: boolean }) {
  const pathname = usePathname();

  function active(href: string): boolean {
    return href === "/" ? pathname === "/" : pathname.startsWith(href);
  }

  return (
    <header className="sticky top-0 z-30 border-b border-[color:var(--color-line)] bg-white/85 backdrop-blur-sm">
      <div className="mx-auto flex h-16 max-w-[84rem] items-center gap-6 px-5">
        <Link href="/" className="no-underline" aria-label="Evidence Engine, go to the workbench">
          <Logo />
        </Link>

        <nav aria-label="Main" className="ml-2 hidden md:block">
          <ul className="m-0 flex list-none items-center gap-1 p-0">
            {LINKS.map((link) => {
              const current = active(link.href);
              return (
                <li key={link.href}>
                  <Link
                    href={link.href}
                    aria-current={current ? "page" : undefined}
                    className={`inline-flex h-9 items-center rounded-lg px-3 text-sm font-medium no-underline transition-colors ${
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
        </nav>

        <div className="ml-auto flex items-center gap-3">
          <span className="pill hidden border-[color:var(--color-line-strong)] bg-page text-muted sm:inline-flex">
            Research use only
          </span>
          {signedIn ? <SignOutButton /> : null}
        </div>
      </div>
    </header>
  );
}
