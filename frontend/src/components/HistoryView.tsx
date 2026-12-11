"use client";

import { useEffect, useMemo, useState } from "react";
import { api } from "@/lib/api";
import type { AnalysisSummary, JobState } from "@/lib/types";
import { AnalysesTable } from "./AnalysesTable";
import { Alert, ButtonLink, EmptyState, PageHeader, Section, Spinner } from "./ui";

export function HistoryView() {
  const [rows, setRows] = useState<AnalysisSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [state, setState] = useState<JobState | "all">("all");
  const [query, setQuery] = useState("");

  useEffect(() => {
    let cancelled = false;
    api
      .analyses()
      .then((r) => !cancelled && setRows(r))
      .catch((e: Error) => !cancelled && setError(e.message));
    return () => {
      cancelled = true;
    };
  }, []);

  const filtered = useMemo(
    () =>
      (rows ?? []).filter(
        (r) => (state === "all" || r.state === state) && r.prescription_name.toLowerCase().includes(query.toLowerCase()),
      ),
    [rows, state, query],
  );

  return (
    <>
      <PageHeader
        title="History"
        description="All analyses stored on this server, newest first."
        actions={<ButtonLink href="/analysis/new">New analysis</ButtonLink>}
      />
      {error && <Alert tone="error">{error}</Alert>}
      <Section
        title={rows ? `${filtered.length} of ${rows.length} analyses` : "Analyses"}
        aside={
          <div className="flex gap-2">
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search prescription file"
              className="rounded border border-line px-2 py-1 text-sm"
            />
            <select
              value={state}
              onChange={(e) => setState(e.target.value as JobState | "all")}
              className="rounded border border-line px-2 py-1 text-sm"
            >
              <option value="all">All states</option>
              <option value="completed">Completed</option>
              <option value="running">Running</option>
              <option value="failed">Failed</option>
            </select>
          </div>
        }
      >
        {!rows && !error && (
          <div className="flex items-center gap-2 text-sm text-ink-muted">
            <Spinner /> Loading…
          </div>
        )}
        {rows && filtered.length > 0 && <AnalysesTable rows={filtered} />}
        {rows && filtered.length === 0 && <EmptyState title={rows.length ? "No analyses match the filter" : "No analyses yet"} />}
      </Section>
    </>
  );
}
