"use client";

import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { api, UPLOAD_LIMITS } from "@/lib/api";
import { formatBytes } from "@/lib/format";
import { Alert, buttonClass, PageHeader, Section, Spinner } from "./ui";

interface Picked {
  id: string;
  file: File;
  preview: string | null;
  error: string | null;
}

function extension(name: string) {
  const dot = name.lastIndexOf(".");
  return dot >= 0 ? name.slice(dot).toLowerCase() : "";
}

function checkFile(file: File, allowed: string[]): string | null {
  if (!allowed.includes(extension(file.name))) return `Unsupported type (${extension(file.name) || "no extension"}).`;
  if (file.size === 0) return "File is empty.";
  if (file.size > UPLOAD_LIMITS.maxFileMb * 1024 * 1024) return `Larger than ${UPLOAD_LIMITS.maxFileMb} MB.`;
  return null;
}

function toPicked(file: File, allowed: string[]): Picked {
  const error = checkFile(file, allowed);
  const isImage = file.type.startsWith("image/") || [".avif", ".webp"].includes(extension(file.name));
  return {
    id: `${file.name}-${file.size}-${file.lastModified}-${Math.random().toString(36).slice(2, 7)}`,
    file,
    preview: !error && isImage ? URL.createObjectURL(file) : null,
    error,
  };
}

export function NewAnalysisForm() {
  const router = useRouter();
  const [prescription, setPrescription] = useState<Picked | null>(null);
  const [strips, setStrips] = useState<Picked[]>([]);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Revoke preview URLs when files are removed or the page unmounts.
  const urls = useRef<string[]>([]);
  useEffect(() => {
    urls.current = [prescription?.preview, ...strips.map((s) => s.preview)].filter(Boolean) as string[];
  }, [prescription, strips]);
  useEffect(() => () => urls.current.forEach((u) => URL.revokeObjectURL(u)), []);

  const remove = (picked: Picked) => {
    if (picked.preview) URL.revokeObjectURL(picked.preview);
    setStrips((current) => current.filter((s) => s.id !== picked.id));
  };

  const addStrips = (files: FileList | File[]) => {
    const next = Array.from(files).map((f) => toPicked(f, UPLOAD_LIMITS.stripExtensions));
    setStrips((current) => [...current, ...next]);
  };

  const setRx = (files: FileList | File[]) => {
    const file = Array.from(files)[0];
    if (!file) return;
    if (prescription?.preview) URL.revokeObjectURL(prescription.preview);
    setPrescription(toPicked(file, UPLOAD_LIMITS.prescriptionExtensions));
  };

  const problems: string[] = [];
  if (!prescription) problems.push("Add a prescription (PDF or image).");
  else if (prescription.error) problems.push(`Prescription: ${prescription.error}`);
  if (strips.length === 0) problems.push("Add at least one medicine strip photo.");
  if (strips.length > UPLOAD_LIMITS.maxStrips) problems.push(`At most ${UPLOAD_LIMITS.maxStrips} strip images per analysis.`);
  const invalidStrips = strips.filter((s) => s.error);
  if (invalidStrips.length) problems.push(`Remove ${invalidStrips.length} invalid strip file(s).`);

  const submit = async () => {
    if (problems.length || !prescription) return;
    setSubmitting(true);
    setError(null);
    try {
      const job = await api.createAnalysis(
        prescription.file,
        strips.map((s) => s.file),
      );
      router.push(`/processing?id=${job.id}`);
    } catch (e) {
      setError((e as Error).message);
      setSubmitting(false);
    }
  };

  return (
    <>
      <PageHeader
        title="New analysis"
        description="Upload one digital prescription and photos of the dispensed medicine strips. Each strip is read, identified and matched to a prescription line."
      />
      {error && <Alert tone="error">{error}</Alert>}

      <Section title="1. Prescription">
        <DropZone
          label="Drop the prescription here or click to choose"
          hint="PDF (text is read directly when available) or image: PNG, JPG, WEBP, TIFF, BMP. Handwritten prescriptions are not supported."
          accept={UPLOAD_LIMITS.prescriptionExtensions.join(",")}
          multiple={false}
          onFiles={setRx}
        />
        {prescription && (
          <ul className="mt-3">
            <FileRow picked={prescription} onRemove={() => setPrescription(null)} />
          </ul>
        )}
      </Section>

      <Section
        title="2. Medicine strips"
        aside={<span className="text-xs text-ink-muted">{strips.length} / {UPLOAD_LIMITS.maxStrips}</span>}
      >
        <DropZone
          label="Drop strip photos here or click to choose"
          hint="One strip per photo, printed side visible, in focus. PNG, JPG, WEBP, AVIF, TIFF, BMP; up to 15 MB each."
          accept={UPLOAD_LIMITS.stripExtensions.join(",")}
          multiple
          onFiles={addStrips}
        />
        {strips.length > 0 && (
          <ul className="mt-3 grid grid-cols-1 gap-2 md:grid-cols-2">
            {strips.map((s) => (
              <FileRow key={s.id} picked={s} onRemove={() => remove(s)} />
            ))}
          </ul>
        )}
      </Section>

      <div className="flex flex-wrap items-center gap-4">
        <button type="button" className={buttonClass("primary")} disabled={problems.length > 0 || submitting} onClick={submit}>
          {submitting ? (
            <span className="flex items-center gap-2">
              <Spinner /> Uploading…
            </span>
          ) : (
            "Start analysis"
          )}
        </button>
        {problems.length > 0 && <p className="text-sm text-ink-muted">{problems[0]}</p>}
      </div>
    </>
  );
}

function DropZone({
  label,
  hint,
  accept,
  multiple,
  onFiles,
}: {
  label: string;
  hint: string;
  accept: string;
  multiple: boolean;
  onFiles: (files: FileList | File[]) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  return (
    <div
      role="button"
      tabIndex={0}
      onClick={() => input.current?.click()}
      onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        if (e.dataTransfer.files.length) onFiles(e.dataTransfer.files);
      }}
      className={`cursor-pointer rounded-md border border-dashed px-6 py-8 text-center ${
        over ? "border-blue-muted bg-blue-soft" : "border-line bg-canvas hover:border-blue-muted"
      }`}
    >
      <p className="text-sm font-medium text-navy-800">{label}</p>
      <p className="mt-1 text-xs text-ink-muted">{hint}</p>
      <input
        ref={input}
        type="file"
        className="hidden"
        accept={accept}
        multiple={multiple}
        onChange={(e) => {
          if (e.target.files?.length) onFiles(e.target.files);
          e.target.value = "";
        }}
      />
    </div>
  );
}

function FileRow({ picked, onRemove }: { picked: Picked; onRemove: () => void }) {
  return (
    <li
      className={`flex items-center gap-3 rounded-md border px-3 py-2 ${picked.error ? "border-red-bad/40 bg-red-soft" : "border-line bg-white"}`}
    >
      <div className="flex h-12 w-12 shrink-0 items-center justify-center overflow-hidden rounded border border-line bg-canvas text-[10px] text-ink-muted">
        {picked.preview ? (
          // eslint-disable-next-line @next/next/no-img-element -- local object URL preview
          <img src={picked.preview} alt="" className="h-full w-full object-cover" />
        ) : (
          extension(picked.file.name).slice(1).toUpperCase() || "FILE"
        )}
      </div>
      <div className="min-w-0 flex-1">
        <div className="truncate text-sm font-medium">{picked.file.name}</div>
        <div className={`text-xs ${picked.error ? "text-red-bad" : "text-ink-muted"}`}>
          {picked.error ?? formatBytes(picked.file.size)}
        </div>
      </div>
      <button
        type="button"
        onClick={onRemove}
        className="rounded px-2 py-1 text-xs font-medium text-ink-muted hover:bg-canvas hover:text-red-bad"
        aria-label={`Remove ${picked.file.name}`}
      >
        Remove
      </button>
    </li>
  );
}
