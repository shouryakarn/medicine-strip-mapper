"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/", label: "Dashboard" },
  { href: "/analysis/new", label: "New Analysis" },
  { href: "/history", label: "History" },
];

export function NavBar() {
  const pathname = usePathname();
  return (
    <header className="bg-navy-900 text-white">
      <div className="mx-auto flex h-14 max-w-7xl items-center gap-8 px-6">
        <Link href="/" className="text-[15px] font-semibold tracking-tight">
          Medicine Strip Mapper
        </Link>
        <nav className="flex gap-1 text-sm">
          {LINKS.map((link) => {
            const active = link.href === "/" ? pathname === "/" : pathname.startsWith(link.href);
            return (
              <Link
                key={link.href}
                href={link.href}
                className={`rounded px-3 py-1.5 ${active ? "bg-navy-700 text-white" : "text-blue-100/80 hover:text-white"}`}
              >
                {link.label}
              </Link>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
