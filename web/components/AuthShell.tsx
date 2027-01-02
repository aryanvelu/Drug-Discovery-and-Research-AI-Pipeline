import Link from "next/link";
import { Logo } from "@/components/brand/Logo";

/**
 * One centred card on the dotted field, with the wordmark above it: the frame `/sign-in` and
 * `/sign-up` share.
 *
 * It exists so the two pages cannot drift apart visually, and so the Clerk component inside them sits
 * in this product's own chrome rather than on a bare page.
 */
export function AuthShell({
  eyebrow,
  heading,
  children,
}: {
  eyebrow: string;
  heading: string;
  children: React.ReactNode;
}) {
  return (
    <div className="grid-backdrop">
      <div className="mx-auto flex max-w-md flex-col items-center px-5 py-16 sm:py-24">
        <Link href="/" className="no-underline" aria-label="Evidence Engine, go to the workbench">
          <Logo />
        </Link>
        <div className="card mt-8 w-full p-7">
          <p className="eyebrow m-0">{eyebrow}</p>
          <h1 className="m-0 mt-1.5 text-2xl font-semibold text-ink">{heading}</h1>
          {children}
        </div>
      </div>
    </div>
  );
}
