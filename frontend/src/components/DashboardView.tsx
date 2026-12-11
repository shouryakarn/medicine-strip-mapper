"use client";

import { useEffect, useState } from "react";
import { api, API_BASE_URL } from "@/lib/api";
import type { DashboardStats, HealthResponse } from "@/lib/types";
import { formatSeconds } from "@/lib/format";
import { AnalysesTable } from "./AnalysesTable";
import { Alert, ButtonLink, EmptyState, PageHeader, Section, Spinner, Stat } from "./ui";

export function DashboardView() {
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    Promise.all([api.dashboard(), api.health()])
      .then(([s, h]) => {
        if (!cancelled) {
          setStats(s);
          setHealth(h);
          setError(null);
        }
      })
      .catch((e: Error) => !cancelled && setError(e.message));
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <>
      <PageHeader
        title="Dashboard"
        description="Figures below are computed from the analyses stored on this server; nothing is estimated."
        actions={<ButtonLink href="/analysis/new">New analysis</ButtonLink>}
      />
      {error && <Alert tone="error">{error}</Alert>}
      {!stats && !error && (
        <div className="flex items-center gap-2 text-sm text-ink-muted">
          <Spinner /> Loading…
        </div>
      )}

      {stats && (
        <>
          <div className="mb-6 grid grid-cols-2 gap-3 md:grid-cols-4">
            <Stat label="Analyses completed" value={stats.completed_analyses} hint={`${stats.failed_analyses} failed, ${stats.running_analyses} running`} />
            <Stat label="Strips processed" value={stats.strips_processed} hint={`Avg. analysis ${formatSeconds(stats.average_duration_seconds)}`} />
            <Stat label="Matched" value={stats.matched} />
            <Stat label="Needs verification / Unmatched" value={`${stats.needs_verification} / ${stats.unmatched}`} />
          </div>

          <Section title="Recent analyses">
            {stats.recent.length ? (
              <AnalysesTable rows={stats.recent} />
            ) : (
              <EmptyState title="No analyses yet">Start by uploading a prescription and photos of the medicine strips.</EmptyState>
            )}
          </Section>
        </>
      )}

      {health && (
        <Section title="System status">
          {health.issues.map((issue) => (
            <Alert key={issue} tone="warning">
              {issue}
            </Alert>
          ))}
          <dl className="grid grid-cols-1 gap-x-8 gap-y-2 text-sm sm:grid-cols-2">
            <Row label="Backend" value={`${API_BASE_URL} (${health.status})`} />
            <Row
              label="Medicine database"
              value={`${health.medicine_database.products?.toLocaleString()} products, ${health.medicine_database.ingredients?.toLocaleString()} ingredients`}
            />
            <Row label="Tesseract (prescription OCR)" value={health.tesseract ?? "not found"} />
            <Row label="Strip OCR models" value={health.ocr_models_loaded ? "loaded" : "loading on first use"} />
            <Row
              label="AI fallback (Gemini)"
              value={health.llm_configured ? `configured (${health.llm_model})` : "not configured (optional)"}
            />
          </dl>
        </Section>
      )}
    </>
  );
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex justify-between gap-4 border-b border-line py-1.5 last:border-0">
      <dt className="text-ink-muted">{label}</dt>
      <dd className="text-right font-medium">{value}</dd>
    </div>
  );
}
