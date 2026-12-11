import type { Metadata } from "next";
import { NavBar } from "@/components/NavBar";
import "./globals.css";

export const metadata: Metadata = {
  title: "Medicine Strip Mapper",
  description: "Match medicine strip photos to prescription lines with traceable evidence.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="flex min-h-full flex-col">
        <NavBar />
        <main className="mx-auto w-full max-w-7xl flex-1 px-6 py-8">{children}</main>
        <footer className="border-t border-line bg-white">
          <div className="mx-auto max-w-7xl px-6 py-3 text-xs text-ink-muted">
            Decision support only. Every result must be checked by a pharmacist before dispensing.
          </div>
        </footer>
      </body>
    </html>
  );
}
