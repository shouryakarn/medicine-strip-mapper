import { Suspense } from "react";
import { ProcessingView } from "@/components/ProcessingView";
import { Spinner } from "@/components/ui";

export default function ProcessingPage() {
  return (
    <Suspense
      fallback={
        <div className="flex items-center gap-2 text-sm text-ink-muted">
          <Spinner /> Loading…
        </div>
      }
    >
      <ProcessingView />
    </Suspense>
  );
}
