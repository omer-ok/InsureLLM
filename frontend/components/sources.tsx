import { BookOpen, ChevronDown, FileText } from "lucide-react";
import type { Source } from "@/lib/types";

function sourceName(source: Source) {
  const path = typeof source.metadata.source === "string" ? source.metadata.source : "Document";
  return path.split(/[\\/]/).pop() || path;
}
export default function Sources({ sources }: { sources: Source[] }) {
  if (!sources.length) return <p className="mt-4 text-sm text-slate-500">No supporting document excerpts were returned for this answer.</p>;
  return <details className="sources group mt-5">
    <summary className="inline-flex cursor-pointer list-none items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-medium text-slate-600 transition hover:border-blue-200 hover:text-blue-700">
      <BookOpen size={15} /> {sources.length} {sources.length === 1 ? "source excerpt" : "source excerpts"} <ChevronDown className="transition group-open:rotate-180" size={15} />
    </summary>
    <div className="mt-3 space-y-2">
      {sources.map((source, i) => <details key={i} className="rounded-xl border border-slate-200 bg-white text-sm">
        <summary className="flex cursor-pointer list-none items-start gap-2 px-3 py-3 font-medium text-slate-700"><FileText size={15} className="mt-0.5 shrink-0 text-blue-500"/><span className="min-w-0 flex-1 break-words">{sourceName(source)}</span><ChevronDown size={15} className="shrink-0" /></summary>
        <div className="border-t border-slate-100 px-4 py-3 text-slate-600">
          {Object.entries(source.metadata).filter(([key]) => key !== "source").map(([key, value]) => <p key={key} className="mb-2 text-xs text-slate-500"><span className="font-semibold capitalize">{key}: </span>{typeof value === "object" ? JSON.stringify(value) : String(value)}</p>)}
          <p className="whitespace-pre-wrap leading-6">{source.content}</p>
        </div>
      </details>)}
    </div>
  </details>;
}
