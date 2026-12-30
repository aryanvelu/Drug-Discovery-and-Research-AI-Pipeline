import type { Metadata } from "next";
import Link from "next/link";
import { DemoNotice } from "@/components/DemoNotice";
import { SignOutButton } from "@/components/SignOutButton";
import { demoMode } from "@/lib/demo";
import "./globals.css";

export const metadata: Metadata = {
  title: "Drug-discovery agent platform",
  description:
    "Run the research agents and read their results with every citation, evidence tier and " +
    "dropped claim in view.",
};

/**
 * The shell every page is rendered inside.
 *
 * It is a server component, which is what lets it ask `demoMode()` once and put the demonstration
 * notice above the fold on **every** page — the honesty requirement is that a visitor reads it, not
 * that it exists somewhere in the repository. The sign-out button is hidden in demo mode for the same
 * reason it hides itself on `/login`: there is nothing to sign out of when nothing is signed in to.
 */
export default function RootLayout({ children }: { children: React.ReactNode }) {
  const demo = demoMode().demo;

  return (
    <html lang="en">
      <body>
        <a href="#main" className="visually-hidden">
          Skip to the main content
        </a>
        {demo ? <DemoNotice variant="banner" /> : null}
        <header className="border-b border-[color:var(--line)] bg-white">
          <div className="mx-auto flex max-w-5xl flex-wrap items-baseline gap-x-4 gap-y-1 px-4 py-3">
            <Link href="/" className="text-base font-semibold text-slate-900 no-underline">
              Drug-discovery agent platform
            </Link>
            <p className="text-sm text-[color:var(--muted)]">
              Research use only. Every claim carries its sources and its evidence tier.
            </p>
            <div className="ml-auto">{demo ? null : <SignOutButton />}</div>
          </div>
        </header>
        <main id="main" className="mx-auto max-w-5xl px-4 py-6">
          {children}
        </main>
        <footer className="mx-auto max-w-5xl px-4 pb-10 pt-4 text-xs text-[color:var(--muted)]">
          <p>
            Results are produced by language-model agents over public data sources. A{" "}
            <strong>computational prediction</strong> is never an established fact, and a dropped
            claim is never a citable one.
          </p>
        </footer>
      </body>
    </html>
  );
}
