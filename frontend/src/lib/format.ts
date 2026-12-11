export function formatDateTime(value: string | null | undefined): string {
  if (!value) return "—";
  const date = new Date(value);
  return date.toLocaleString(undefined, {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function formatSeconds(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  if (value < 60) return `${value.toFixed(1)} s`;
  const minutes = Math.floor(value / 60);
  return `${minutes} min ${Math.round(value % 60)} s`;
}

export function formatScore(value: number | null | undefined): string {
  if (value === null || value === undefined) return "n/a";
  return value.toFixed(2);
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

export function titleCase(value: string): string {
  return value.replace(/\b\w/g, (c) => c.toUpperCase());
}

export const SOURCE_LABELS: Record<string, string> = {
  ingredient_vocabulary: "Ingredient name (database)",
  ingredient_vocabulary_partial: "Partly recognised ingredients",
  brand_exact: "Brand name (database)",
  brand_fuzzy: "Approximate brand match",
  llm_verified: "Gemini-assisted, database-verified",
  ambiguous: "Ambiguous name",
  unresolved: "Not found in database",
  ocr: "Ingredient names on strip",
  ocr_with_partner: "Ingredient names on strip (combination completed)",
  ocr_with_brand: "Ingredient names + brand on strip",
  brand: "Brand name on strip",
  none: "Not identified",
};
