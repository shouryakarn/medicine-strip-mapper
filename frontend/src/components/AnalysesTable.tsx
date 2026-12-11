import Link from "next/link";
import type { AnalysisSummary } from "@/lib/types";
import { formatDateTime, formatSeconds } from "@/lib/format";
import { StatusBadge, Td, Th } from "./ui";

export function AnalysesTable({ rows }: { rows: AnalysisSummary[] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse">
        <thead className="border-b border-line">
          <tr>
            <Th>Started</Th>
            <Th>Prescription</Th>
            <Th className="text-right">Strips</Th>
            <Th className="text-right">Matched</Th>
            <Th className="text-right">To verify</Th>
            <Th className="text-right">Unmatched</Th>
            <Th>Duration</Th>
            <Th>State</Th>
            <Th />
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const href = row.state === "completed" ? `/results?id=${row.id}` : `/processing?id=${row.id}`;
            return (
              <tr key={row.id} className="border-b border-line last:border-0 hover:bg-canvas">
                <Td className="whitespace-nowrap text-ink-muted">{formatDateTime(row.created_at)}</Td>
                <Td className="max-w-64 truncate font-medium">{row.prescription_name}</Td>
                <Td className="text-right tabular-nums">{row.strip_count}</Td>
                <Td className="text-right tabular-nums">{row.counts?.matched ?? "—"}</Td>
                <Td className="text-right tabular-nums">{row.counts?.needs_verification ?? "—"}</Td>
                <Td className="text-right tabular-nums">{row.counts?.unmatched ?? "—"}</Td>
                <Td className="whitespace-nowrap text-ink-muted">{formatSeconds(row.duration_seconds)}</Td>
                <Td>
                  <StatusBadge status={row.state} />
                </Td>
                <Td className="text-right">
                  <Link href={href} className="text-sm font-medium text-blue-muted hover:underline">
                    {row.state === "completed" ? "View results" : "View"}
                  </Link>
                </Td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
