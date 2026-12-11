// Thin client for the FastAPI backend. The browser talks to the backend
// directly; no API keys ever live in the frontend.

import type {
  AnalysisResult,
  AnalysisSummary,
  DashboardStats,
  HealthResponse,
  JobStatus,
} from "./types";

export const API_BASE_URL = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000").replace(/\/$/, "");

// Client-side limits mirror the backend defaults; the backend re-validates everything.
export const UPLOAD_LIMITS = {
  maxFileMb: 15,
  maxStrips: 20,
  stripExtensions: [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".avif"],
  prescriptionExtensions: [".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"],
};

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public code?: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, { cache: "no-store", ...init });
  } catch {
    throw new ApiError(
      `Cannot reach the backend at ${API_BASE_URL}. Make sure it is running (see README).`,
      0,
      "network",
    );
  }
  if (!response.ok) {
    let message = `Request failed (${response.status}).`;
    let code: string | undefined;
    try {
      const body = await response.json();
      if (body?.error?.message) {
        message = body.error.message;
        code = body.error.code;
      } else if (Array.isArray(body?.detail)) {
        message = body.detail.map((d: { msg?: string }) => d.msg).join(" ");
      }
    } catch {
      /* keep default message */
    }
    throw new ApiError(message, response.status, code);
  }
  return (await response.json()) as T;
}

export const api = {
  health: () => request<HealthResponse>("/api/health"),
  dashboard: () => request<DashboardStats>("/api/dashboard"),
  analyses: () => request<AnalysisSummary[]>("/api/analyses"),
  job: (id: string) => request<JobStatus>(`/api/analyses/${encodeURIComponent(id)}`),
  result: (id: string) => request<AnalysisResult>(`/api/analyses/${encodeURIComponent(id)}/result`),
  createAnalysis: (prescription: File, strips: File[]) => {
    const form = new FormData();
    form.append("prescription", prescription);
    strips.forEach((file) => form.append("strips", file));
    return request<JobStatus>("/api/analyses", { method: "POST", body: form });
  },
};

export const reportUrl = (id: string, kind: "mapping" | "prescription" | "candidates") =>
  `${API_BASE_URL}/api/analyses/${encodeURIComponent(id)}/report.csv?kind=${kind}`;

export const fileUrl = (id: string, name: string) =>
  `${API_BASE_URL}/api/analyses/${encodeURIComponent(id)}/files/${encodeURIComponent(name)}`;
