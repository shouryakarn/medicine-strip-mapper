"use client";

import { useSearchParams } from "next/navigation";
import { Fragment, useEffect, useMemo, useState } from "react";
import { api, fileUrl, reportUrl } from "@/lib/api";
import type { AnalysisResult, MatchResult, MatchStatus, StripProfile } from "@/lib/types";
import { formatDateTime, formatScore, formatSeconds, SOURCE_LABELS } from "@/lib/format";
import { Alert, ButtonLink, buttonClass, EmptyState, PageHeader, Section, Spinner, Stat, StatusBadge, Td, Th } from "./ui";

type Filter = MatchStatus | "all";

export function ResultsView() {
  const id = useSearchParams().get("id");
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState<Filter>("all");
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState<string | null>(null);

  useEffect(() => {
    if (!id) return;
    let cancelled = false;
    api
      .result(id)
      .then((r) => !cancelled && setResult(r))
      .catch((e: Error) => !cancelled && setError(e.message));
    return () => {
      cancelled = true;
    };
  }, [id]);

  const profiles = useMemo(
    () => new Map((result?.strips ?? []).map((s) => [s.stored_name, s] as [string, StripProfile])),
    [result],
  );

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (result?.matches ?? []).filter((m) => {
      if (filter !== "all" && m.status !== filter) return false;
      if (!q) return true;
      return [m.image_name, m.prescription_medicine ?? "", ...m.strip_ingredients, m.strip_brand ?? ""]
        .join(" ")
        .toLowerCase()
        .includes(q);
    });
  }, [result, filter, query]);

  if (!id) return <Alert tone="error">No analysis id was given.</Alert>;
  if (error)
    return (
      <>
        <PageHeader title="Results" />
        <Alert tone="error">{error}</Alert>
        <ButtonLink href={`/processing?id=${id}`} variant="secondary">
          View processing status
        </ButtonLink>
      </>
    );
  if (!result)
    return (
      <div className="flex items-center gap-2 text-sm text-ink-muted">
        <Spinner /> Loading results…
      </div>
    );

  const rx = result.prescription;
  const statusByRecord = new Map(result.item_statuses.map((s) => [s.record_number, s]));

  return (
    <>
      <PageHeader
        title="Results"
        description={`${rx?.source_file ?? "Prescription"} · ${result.strips.length} strip image(s) · ${formatDateTime(
          result.created_at,
        )} · processed in ${formatSeconds(result.duration_seconds)}`}
        actions={
          <>
            <a className={buttonClass("primary")} href={reportUrl(result.id, "mapping")}>
              Download mapping CSV
            </a>
            <a className={buttonClass("secondary")} href={reportUrl(result.id, "prescription")}>
              Prescription CSV
            </a>
            <a className={buttonClass("secondary")} href={reportUrl(result.id, "candidates")}>
              All candidate scores
            </a>
          </>
        }
      />

      {result.messages.map((m) => (
        <Alert key={m} tone="warning">
          {m}
        </Alert>
      ))}

      <div className="mb-6 grid grid-cols-1 gap-3 sm:grid-cols-3">
        <Stat label="Matched" value={result.counts.matched} hint="Identical ingredients, no conflicts" />
        <Stat label="Needs verification" value={result.counts.needs_verification} hint="Assigned, but check the reasons" />
        <Stat label="Unmatched" value={result.counts.unmatched} hint="No compatible prescription line" />
      </div>

      <Section
        title="Strip to prescription mapping"
        aside={
          <div className="flex gap-2">
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search"
              className="w-40 rounded border border-line px-2 py-1 text-sm"
            />
            <select
              value={filter}
              onChange={(e) => setFilter(e.target.value as Filter)}
              className="rounded border border-line px-2 py-1 text-sm"
            >
              <option value="all">All statuses</option>
              <option value="Matched">Matched</option>
              <option value="Needs Verification">Needs verification</option>
              <option value="Unmatched">Unmatched</option>
            </select>
          </div>
        }
      >
        {rows.length === 0 ? (
          <EmptyState title="No strips match the filter" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full border-collapse">
              <thead className="border-b border-line">
                <tr>
                  <Th>Strip</Th>
                  <Th>Read from strip</Th>
                  <Th>Prescription line</Th>
                  <Th>Status</Th>
                  <Th className="text-right">Confidence</Th>
                  <Th />
                </tr>
              </thead>
              <tbody>
                {rows.map((m) => (
                  <Fragment key={m.stored_name}>
                    <tr className="border-b border-line hover:bg-canvas">
                      <Td>
                        <div className="flex items-center gap-3">
                          <Thumb src={fileUrl(result.id, m.oriented_name ?? m.stored_name)} />
                          <span className="font-medium">{m.image_name}</span>
                        </div>
                      </Td>
                      <Td>
                        <div>{m.strip_ingredients.length ? m.strip_ingredients.join(" + ") : <span className="text-ink-muted">—</span>}</div>
                        <div className="text-xs text-ink-muted">
                          {[m.strip_strengths.slice(0, 3).join(", "), m.strip_dosage_form, m.strip_brand && `brand: ${m.strip_brand}`]
                            .filter(Boolean)
                            .join(" · ")}
                        </div>
                      </Td>
                      <Td>
                        {m.record_number ? (
                          <>
                            <div>
                              <span className="text-ink-muted">#{m.record_number}</span> {m.prescription_medicine}
                            </div>
                            <div className="text-xs text-ink-muted">
                              {[m.prescription_strength, m.prescription_frequency, m.prescription_duration].filter(Boolean).join(" · ")}
                            </div>
                          </>
                        ) : (
                          <span className="text-ink-muted">—</span>
                        )}
                      </Td>
                      <Td>
                        <StatusBadge status={m.status} />
                        {m.status !== "Matched" && m.reasons[0] && (
                          <div className="mt-1 max-w-72 text-xs text-ink-muted">{m.reasons[0]}</div>
                        )}
                      </Td>
                      <Td className="text-right tabular-nums">
                        {m.confidence > 0 ? (
                          <>
                            {m.confidence.toFixed(0)}
                            <div className="text-xs text-ink-muted">{m.confidence_label}</div>
                          </>
                        ) : (
                          <span className="text-ink-muted">—</span>
                        )}
                      </Td>
                      <Td className="text-right">
                        <button
                          type="button"
                          onClick={() => setOpen(open === m.stored_name ? null : m.stored_name)}
                          className="text-sm font-medium text-blue-muted hover:underline"
                          aria-expanded={open === m.stored_name}
                        >
                          {open === m.stored_name ? "Hide" : "Details"}
                        </button>
                      </Td>
                    </tr>
                    {open === m.stored_name && (
                      <tr className="border-b border-line bg-canvas">
                        <td colSpan={6} className="p-4">
                          <MatchDetail analysisId={result.id} match={m} profile={profiles.get(m.stored_name)} />
                        </td>
                      </tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="mt-3 text-xs text-ink-muted">
          Confidence is a heuristic 0–100 score built from the match score and the quality of the evidence (OCR quality,
          how ingredients were identified, database verification, strength agreement, ambiguity). It is not a probability.
        </p>
      </Section>

      <Section
        title="Prescription lines"
        aside={
          rx && (
            <span className="text-xs text-ink-muted">
              {rx.input_type === "pdf_text" ? "Read from PDF text layer" : rx.input_type === "pdf_ocr" ? "Scanned PDF, OCR" : "Image, OCR"}
            </span>
          )
        }
      >
        {rx?.messages.map((m) => (
          <Alert key={m} tone="info">
            {m}
          </Alert>
        ))}
        {!rx || rx.items.length === 0 ? (
          <EmptyState title="No medicine lines were read from the prescription" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full border-collapse">
              <thead className="border-b border-line">
                <tr>
                  <Th>#</Th>
                  <Th>Medicine</Th>
                  <Th>Active ingredients</Th>
                  <Th>Strength</Th>
                  <Th>Dosage</Th>
                  <Th>Duration</Th>
                  <Th>Strip</Th>
                </tr>
              </thead>
              <tbody>
                {rx.items.map((item) => {
                  const status = statusByRecord.get(item.record_number);
                  return (
                    <tr key={item.record_number} className="border-b border-line last:border-0">
                      <Td className="text-ink-muted">{item.record_number}</Td>
                      <Td>
                        <div className="font-medium">{item.medicine_name}</div>
                        <div className="text-xs text-ink-muted">{item.dosage_form ?? ""}</div>
                      </Td>
                      <Td>
                        <div>{item.ingredients.length ? item.ingredients.join(" + ") : <span className="text-ink-muted">unknown</span>}</div>
                        <div className="text-xs text-ink-muted">
                          {SOURCE_LABELS[item.resolution_source] ?? item.resolution_source}
                          {item.resolution_verified ? " · verified" : ""}
                        </div>
                        {item.notes.map((n) => (
                          <div key={n} className="mt-0.5 text-xs text-amber-warn">
                            {n}
                          </div>
                        ))}
                      </Td>
                      <Td>{item.strength_text ?? (item.strengths.join(", ") || "—")}</Td>
                      <Td>
                        <div>{item.frequency_meaning ?? item.frequency ?? "—"}</div>
                        <div className="text-xs text-ink-muted">{item.instructions ?? ""}</div>
                      </Td>
                      <Td>{item.duration ?? "—"}</Td>
                      <Td>
                        {status && <StatusBadge status={status.status} />}
                        {status?.matched_strips.length ? (
                          <div className="mt-1 text-xs text-ink-muted">{status.matched_strips.join(", ")}</div>
                        ) : null}
                      </Td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        {rx?.ocr_text && (
          <details className="mt-4">
            <summary className="cursor-pointer text-sm font-medium text-blue-muted">Show prescription text as read</summary>
            <pre className="mt-2 max-h-80 overflow-auto whitespace-pre-wrap rounded border border-line bg-canvas p-3 font-mono text-xs">
              {rx.ocr_text}
            </pre>
          </details>
        )}
      </Section>
    </>
  );
}

function Thumb({ src }: { src: string }) {
  return (
    <div className="h-12 w-16 shrink-0 overflow-hidden rounded border border-line bg-canvas">
      {/* eslint-disable-next-line @next/next/no-img-element -- served by the backend */}
      <img src={src} alt="" className="h-full w-full object-contain" loading="lazy" />
    </div>
  );
}

function MatchDetail({ analysisId, match, profile }: { analysisId: string; match: MatchResult; profile?: StripProfile }) {
  const s = match.scores;
  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-[260px_1fr]">
      <div className="space-y-2">
        {/* eslint-disable-next-line @next/next/no-img-element -- served by the backend */}
        <img
          src={fileUrl(analysisId, match.oriented_name ?? match.stored_name)}
          alt={`Strip ${match.image_name}`}
          className="w-full rounded border border-line bg-white object-contain"
        />
        <a href={fileUrl(analysisId, match.stored_name)} target="_blank" rel="noreferrer" className="text-xs text-blue-muted hover:underline">
          Open original upload
        </a>
        {profile?.quality && (
          <div className="text-xs text-ink-muted">
            {profile.quality.width}×{profile.quality.height}px · sharpness {profile.quality.sharpness.toFixed(0)} · contrast{" "}
            {profile.quality.contrast.toFixed(0)}
          </div>
        )}
      </div>

      <div className="space-y-4 text-sm">
        <div>
          <h3 className="mb-1 font-semibold text-navy-800">Why this status</h3>
          <ul className="list-disc space-y-0.5 pl-5">
            {match.reasons.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
        </div>

        {match.record_number && (
          <div>
            <h3 className="mb-1 font-semibold text-navy-800">Score breakdown</h3>
            <table className="text-sm">
              <tbody>
                <ScoreRow label="Active ingredients (50%)" value={s.ingredients} />
                <ScoreRow label="Name printed on strip (20%)" value={s.name} />
                <ScoreRow label="Strength (20%)" value={s.strength} />
                <ScoreRow label="Dosage form (10%)" value={s.dosage_form} />
                <ScoreRow label="Total" value={s.total} bold />
              </tbody>
            </table>
            {match.second_best && (
              <p className="mt-1 text-xs text-ink-muted">
                Next best: #{match.second_best.record_number} {match.second_best.medicine_name} ({formatScore(match.second_best.scores.total)})
              </p>
            )}
          </div>
        )}

        {profile && (
          <div>
            <h3 className="mb-1 font-semibold text-navy-800">Strip evidence</h3>
            <p>
              {SOURCE_LABELS[profile.composition_source] ?? profile.composition_source}
              {profile.composition_in_database ? " · combination found in database" : ""}
              {profile.llm_used ? " · Gemini consulted" : ""}
            </p>
            {profile.ingredient_evidence.length > 0 && (
              <p className="text-xs text-ink-muted">
                {profile.ingredient_evidence.map((e) => `${e.ingredient} (${e.tier}, seen ${e.count}×)`).join("; ")}
              </p>
            )}
            {profile.brand_products.length > 0 && (
              <p className="text-xs text-ink-muted">Brand products: {profile.brand_products.slice(0, 4).join(", ")}</p>
            )}
            {profile.messages.length > 0 && (
              <ul className="mt-1 list-disc pl-5 text-xs text-amber-warn">
                {profile.messages.map((m) => (
                  <li key={m}>{m}</li>
                ))}
              </ul>
            )}
          </div>
        )}

        {match.candidates.length > 0 && (
          <div>
            <h3 className="mb-1 font-semibold text-navy-800">All prescription lines considered</h3>
            <table className="w-full border-collapse text-xs">
              <thead>
                <tr className="border-b border-line text-left text-ink-muted">
                  <th className="py-1 pr-3">Line</th>
                  <th className="py-1 pr-3">Ingredients</th>
                  <th className="py-1 pr-3">Strength</th>
                  <th className="py-1 pr-3">Total</th>
                  <th className="py-1">Compatible</th>
                </tr>
              </thead>
              <tbody>
                {match.candidates.map((c) => (
                  <tr key={c.record_number} className="border-b border-line last:border-0">
                    <td className="py-1 pr-3">
                      #{c.record_number} {c.medicine_name}
                    </td>
                    <td className="py-1 pr-3">{c.ingredient_relation}</td>
                    <td className="py-1 pr-3">{c.strength_verdict}</td>
                    <td className="py-1 pr-3 tabular-nums">{formatScore(c.scores.total)}</td>
                    <td className="py-1">{c.compatible ? "yes" : c.rejection_reason ?? "no"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {profile && Object.keys(profile.ocr_texts).length > 0 && (
          <details>
            <summary className="cursor-pointer font-medium text-blue-muted">OCR text ({profile.rotations_read.length} rotation(s) read)</summary>
            {Object.entries(profile.ocr_texts).map(([angle, text]) => (
              <div key={angle} className="mt-2">
                <div className="text-xs text-ink-muted">{angle}°</div>
                <pre className="whitespace-pre-wrap rounded border border-line bg-white p-2 font-mono text-xs">{text || "(no text)"}</pre>
              </div>
            ))}
          </details>
        )}
      </div>
    </div>
  );
}

function ScoreRow({ label, value, bold }: { label: string; value: number | null; bold?: boolean }) {
  return (
    <tr>
      <td className={`pr-6 ${bold ? "font-semibold" : "text-ink-muted"}`}>{label}</td>
      <td className={`tabular-nums ${bold ? "font-semibold" : ""}`}>{value === null ? "unknown" : formatScore(value)}</td>
    </tr>
  );
}
