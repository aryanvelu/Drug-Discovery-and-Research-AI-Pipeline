import type { Metadata } from "next";
import { Inter } from "next/font/google";
import { cookies } from "next/headers";
import { SiteFooter } from "@/components/brand/SiteFooter";
import { SiteHeader } from "@/components/brand/SiteHeader";
import { demoMode } from "@/lib/demo";
import { SESSION_COOKIE, sessionConfig, verifyToken } from "@/lib/session";
import "./globals.css";

/**
 * The shell every page is rendered inside.
 *
 * It is a server component, which is what lets it ask two questions once, on the server, and hand
 * the answers down as props: whether anyone is signed in (so the header shows sign-out only when
 * there is something to sign out of), and whether this deployment has a backend at all.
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

/** Whether the request carries a valid session. Read here so the header never guesses. */
async function signedIn(): Promise<boolean> {
  const config = sessionConfig();
  if (!config.ok) return false;
  const token = (await cookies()).get(SESSION_COOKIE)?.value;
  if (!token) return false;
  // (secret, token), in that order. Both parameters are strings, so passing them the wrong way
  // round type-checks cleanly and fails silently: a real secret contains no ".", so the token
  // split yields one part, every session reads as invalid, and the sign-out button never appears
  // for anyone who is in fact signed in.
  const checked = await verifyToken(config.secret, token);
  return checked.ok;
}

export default async function RootLayout({ children }: { children: React.ReactNode }) {
  // In demo mode nothing is signed in to, so the header's sign-out would have nothing to clear.
  const demo = demoMode().demo;
  const authed = demo ? false : await signedIn();

  return (
    <html lang="en" className={inter.variable}>
      <body className="min-h-screen bg-page">
        <a href="#main" className="visually-hidden">
          Skip to the main content
        </a>
        <SiteHeader signedIn={authed} />
        <main id="main">{children}</main>
        <SiteFooter />
      </body>
    </html>
  );
}
