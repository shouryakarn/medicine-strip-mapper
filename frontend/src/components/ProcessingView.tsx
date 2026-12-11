"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { JobStage, JobStatus } from "@/lib/types";
import { formatDateTime } from "@/lib/format";
import { Alert, ButtonLink, PageHeader, Section, Spinner } from "./ui";

const POLL_MS = 1500;

export function ProcessingView() {
  const id = useSearchParams().get("id");
  const router = useRouter();
  const [job, setJob] = useState<JobStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!id) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const poll = async () => {
      try {
        const next = await api.job(id);
        if (cancelled) return;
        setJob(next);
        setError(null);
        if (next.state === "completed") {
          timer = setTimeout(() => router.replace(`/results?id=${id}`), 800);
          return;
        }
        if (next.state === "failed") return;
      } catch (e) {
        if (cancelled) return;
        setError((e as Error).message);
      }
      timer = setTimeout(poll, POLL_MS);
    };
    poll();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [id, router]);

  if (!id) return <Alert tone="error">No analysis id was given.</Alert>;

  return (
    <>
      <PageHeader
        title="Processing"
        description={job ? `${job.prescription_name} · ${job.strip_names.length} strip image(s) · started ${formatDateTime(job.created_at)}` : undefined}
      />
      {error && <Alert tone="warning">{error} Retrying…</Alert>}
      {job?.state === "failed" && (
        <Alert tone="error">
          {job.error ?? "The analysis failed."}{" "}
          <span className="block pt-2">
            <ButtonLink href="/analysis/new" variant="secondary">
              Start a new analysis
            </ButtonLink>
          </span>
        </Alert>
      )}
      {job?.state === "completed" && <Alert tone="success">Analysis complete. Opening results…</Alert>}

      <Section title="Stages">
        {!job && (
          <div className="flex items-center gap-2 text-sm text-ink-muted">
            <Spinner /> Waiting for the server…
          </div>
        )}
        {job && (
          <ol className="divide-y divide-line">
            {job.stages.map((stage, index) => (
              <StageRow key={stage.key} stage={stage} index={index + 1} />
            ))}
          </ol>
        )}
        {job?.state === "queued" && (
          <p className="mt-3 text-xs text-ink-muted">Queued: analyses run one at a time on this server.</p>
        )}
      </Section>
      <p className="text-xs text-ink-muted">
        The first analysis after starting the server also loads the OCR models (about half a minute). Each strip then takes
        a few seconds on a CPU.
      </p>
    </>
  );
}

function StageRow({ stage, index }: { stage: JobStage; index: number }) {
  const icon = {
    pending: <span className="h-4 w-4 rounded-full border-2 border-line" />,
    running: <Spinner />,
    done: <span className="flex h-4 w-4 items-center justify-center rounded-full bg-green-ok text-[10px] text-white">✓</span>,
    failed: <span className="flex h-4 w-4 items-center justify-center rounded-full bg-red-bad text-[10px] text-white">!</span>,
    skipped: <span className="h-4 w-4 rounded-full border-2 border-dashed border-line" />,
  }[stage.state];
  const seconds =
    stage.started_at && stage.finished_at
      ? (new Date(stage.finished_at).getTime() - new Date(stage.started_at).getTime()) / 1000
      : null;
  return (
    <li className="flex items-start gap-3 py-3">
      <div className="mt-0.5 flex w-4 justify-center">{icon}</div>
      <div className="flex-1">
        <div className="flex justify-between text-sm">
          <span className={stage.state === "pending" ? "text-ink-muted" : "font-medium text-navy-900"}>
            {index}. {stage.label}
          </span>
          {seconds !== null && <span className="text-xs tabular-nums text-ink-muted">{seconds.toFixed(1)} s</span>}
        </div>
        {stage.detail && <div className="mt-0.5 text-xs text-ink-muted">{stage.detail}</div>}
        {stage.state === "running" && stage.progress !== null && (
          <div className="mt-2 h-1.5 w-full max-w-md overflow-hidden rounded bg-blue-soft">
            <div className="h-full bg-blue-muted transition-[width]" style={{ width: `${Math.round(stage.progress * 100)}%` }} />
          </div>
        )}
      </div>
    </li>
  );
}
