import { Suspense } from "react";
import { ResultsView } from "@/components/ResultsView";
import { Spinner } from "@/components/ui";

export default function ResultsPage() {
  return (
    <Suspense
      fallback={
        <div className="flex items-center gap-2 text-sm text-ink-muted">
          <Spinner /> Loading…
        </div>
      }
    >
      <ResultsView />
    </Suspense>
  );
}
