import { ClerkProvider, Show, SignInButton, SignUpButton, UserButton } from "@clerk/nextjs";
import type { Metadata } from "next";
import { Inter } from "next/font/google";
import { Suspense } from "react";
import { SiteFooter } from "@/components/brand/SiteFooter";
import { SiteHeader } from "@/components/brand/SiteHeader";
import { demoMode } from "@/lib/demo";
import "./globals.css";

/**
 * The shell every page is rendered inside.
 *
 * It is a server component, which is what lets `<ClerkProvider>` wrap the app and the account
 * controls decide for themselves what to show: `<Show when="signed-out">` offers sign-in and sign-up,
 * `<Show when="signed-in">` shows Clerk's own account menu. Nothing here reads the session by hand.
 *
 * `<Suspense>` around them is what Clerk's documentation asks for: `<Show>` reads the request, and in
 * an app using Cache Components an unwrapped read fails the build.
 *
 * **There is no demonstration banner here, and that is deliberate.** An earlier version put a
 * standing "sample output" band above the fold of every page, including the live one. It was the
 * loudest thing on the screen and it was usually false: a deployment with a backend configured runs
 * real agents, and a band telling the researcher their result is a sample would be a lie. The
 * sample outputs now live in one place that says what it is — `/examples` — and the only place a
 * notice appears is on a result that genuinely came from a fixture.
 */

const inter = Inter({
  subsets: ["latin"],
  display: "swap",
  variable: "--font-inter",
});

/**
 * One description, used for the `<meta name="description">` and for the link preview, so the two
 * cannot say different things. Every number in it was read out of this repository: seventeen agents
 * are built (1-14 and 17-19; 15 and 16 were cut), which `/about` states and sources in the same words.
 */
const DESCRIPTION =
  "Seventeen research agents over public biomedical data. Every claim carries the sources it " +
  "cites, every fact its evidence tier, and every discarded claim the reason it was discarded.";

export const metadata: Metadata = {
  // No `title.template` here on purpose: `/about` and `/examples` already end their own titles with
  // "— Evidence Engine", so a template would render "Examples — Evidence Engine · Evidence Engine".
  // The pages append the product name themselves; this is only the default for pages that do not.
  title: "Evidence Engine — drug discovery agents",
  description: DESCRIPTION,
  applicationName: "Evidence Engine",
  // Without this a link pasted into a message renders as a bare URL. There is deliberately **no
  // `images` entry**: this app ships no image asset, and a generated preview card would be the one
  // picture in the product that nobody had looked at. Title and description alone are enough for a
  // preview to say what the link is.
  openGraph: {
    type: "website",
    siteName: "Evidence Engine",
    title: "Evidence Engine — drug discovery agents",
    description: DESCRIPTION,
  },
  twitter: {
    card: "summary",
    title: "Evidence Engine — drug discovery agents",
    description: DESCRIPTION,
  },
};

/**
 * Sign-in and sign-up, or the account menu: Clerk picks which from the request's own session.
 *
 * In demo mode there is nothing to sign in to -- no route can reach the agent API or spend a cent --
 * so the header carries no account controls at all rather than offering a sign-in that buys nothing.
 */
function AccountControls() {
  if (demoMode().demo) return null;
  return (
    <Suspense>
      <Show when="signed-out">
        <SignInButton>
          <button type="button" className="btn btn-secondary px-2.5 py-1.5 text-xs">
            Sign in
          </button>
        </SignInButton>
        <SignUpButton>
          <button type="button" className="btn btn-primary px-2.5 py-1.5 text-xs">
            Create account
          </button>
        </SignUpButton>
      </Show>
      <Show when="signed-in">
        <UserButton />
      </Show>
    </Suspense>
  );
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={inter.variable}>
      <body className="min-h-screen bg-page">
        <ClerkProvider>
          <a href="#main" className="visually-hidden">
            Skip to the main content
          </a>
          <SiteHeader accountControls={<AccountControls />} />
          <main id="main">{children}</main>
          <SiteFooter />
        </ClerkProvider>
      </body>
    </html>
  );
}
