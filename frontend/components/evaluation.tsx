"use client";

import { useCallback, useEffect, useState } from "react";
import { AlertCircle, BarChart3, ChevronDown, LoaderCircle, Play, X } from "lucide-react";
import { api, type EvaluationCase, type EvaluationStatus } from "@/lib/types";
import Sources from "./sources";

const metricDescriptions = [
  { key: "mrr", label: "Mean reciprocal rank", max: 1, suffix: "", description: "How early expected keywords appear" },
  { key: "ndcg", label: "Normalized DCG", max: 1, suffix: "", description: "Ranking of keyword matches" },
  { key: "keyword_coverage", label: "Keyword coverage", max: 100, suffix: "%", description: "Expected keywords found in context" },
  { key: "accuracy", label: "Accuracy", max: 5, suffix: " / 5", description: "Judge score for factual accuracy" },
  { key: "completeness", label: "Completeness", max: 5, suffix: " / 5", description: "Judge score for answer coverage" },
  { key: "relevance", label: "Relevance", max: 5, suffix: " / 5", description: "Judge score for relevance" },
] as const;

function Case({ item }: { item: EvaluationCase }) {
  const low = Boolean(item.error || (item.answer && Math.min(item.answer.accuracy, item.answer.completeness, item.answer.relevance) < 3) || (item.retrieval && item.retrieval.keyword_coverage < 50));
  return <details className="case group rounded-xl border border-slate-200 bg-white">
    <summary className="flex cursor-pointer list-none items-start gap-3 px-4 py-4"><span className="min-w-0 flex-1"><span className="mb-1 block text-xs text-slate-400">Question {item.index + 1} · {item.category.replaceAll("_", " ")}</span><span className="block text-sm font-semibold leading-6 text-slate-700">{item.question}</span></span>{low && <span className="rounded-full bg-amber-50 px-2 py-1 text-xs font-medium text-amber-700">{item.error ? "Failed" : "Low score"}</span>}<ChevronDown size={16} className="mt-1 shrink-0 text-slate-400 transition group-open:rotate-180"/></summary>
    <div className="space-y-4 border-t border-slate-100 px-4 py-4 text-sm leading-6 text-slate-600">
      {item.error && <p className="rounded-lg bg-red-50 p-3 text-red-700">{item.error}</p>}
      <div className="grid gap-3 sm:grid-cols-2"><div><h4 className="mb-1 font-semibold text-slate-700">Expected answer</h4><p className="whitespace-pre-wrap">{item.reference_answer}</p></div><div><h4 className="mb-1 font-semibold text-slate-700">Generated answer</h4><p className="whitespace-pre-wrap">{item.generated_answer || "Not available"}</p></div></div>
      {item.retrieval && <p><strong className="text-slate-700">Retrieval:</strong> MRR {item.retrieval.mrr.toFixed(2)} · nDCG {item.retrieval.ndcg.toFixed(2)} · Keyword coverage {item.retrieval.keyword_coverage.toFixed(0)}%</p>}
      {item.answer && <><p><strong className="text-slate-700">Judge:</strong> Accuracy {item.answer.accuracy.toFixed(1)} / 5 · Completeness {item.answer.completeness.toFixed(1)} / 5 · Relevance {item.answer.relevance.toFixed(1)} / 5</p><p><strong className="text-slate-700">Feedback:</strong> {item.answer.feedback}</p></>}
      {item.keywords.length > 0 && <p><strong className="text-slate-700">Expected keywords:</strong> {item.keywords.join(", ")}</p>}
      {item.sources.length > 0 && <Sources sources={item.sources}/>}
    </div>
  </details>;
}

export default function Evaluation({ onClose }: { onClose: () => void }) {
  const [state, setState] = useState<EvaluationStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const refresh = useCallback(async () => {
    try { const data = await api<EvaluationStatus>("/api/evaluation", { cache: "no-store" }); setState(data); setError(null); }
    catch (err) { setError(err instanceof Error ? err.message : "Could not load evaluation."); }
  }, []);
  useEffect(() => { void refresh(); }, [refresh]);
  useEffect(() => {
    if (state?.status !== "running") return;
    const timer = window.setInterval(() => void refresh(), 2500);
    return () => window.clearInterval(timer);
  }, [state?.status, refresh]);
  useEffect(() => {
    const previous = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const key = (event: KeyboardEvent) => { if (event.key === "Escape") onClose(); };
    window.addEventListener("keydown", key);
    return () => { document.body.style.overflow = previous; window.removeEventListener("keydown", key); };
  }, [onClose]);
  async function run() {
    setSubmitting(true); setError(null);
    try { setState(await api<EvaluationStatus>("/api/evaluation/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ limit: 150 }) })); }
    catch (err) { setError(err instanceof Error ? err.message : "Could not start evaluation."); }
    finally { setSubmitting(false); }
  }
  const result = state?.result;
  const attempted = result?.cases.length ?? 0;
  const succeeded = result?.dataset.evaluated_questions ?? 0;
  const failed = result?.cases.filter(item => item.error || !item.retrieval || !item.answer).length ?? 0;
  const incomplete = !!result && (attempted < result.dataset.total_questions || failed > 0);
  const resultLabel = state?.status === "error" ? "Incomplete results"
    : state?.status === "running" ? state.completed > 0 && attempted === state.completed ? "Current results" : "Previous results"
    : "Latest results";
  return <div className="modal-backdrop fixed inset-0 z-50 flex items-end justify-center bg-[#17283a]/40 sm:items-center sm:p-6" onMouseDown={event => { if (event.target === event.currentTarget) onClose(); }}>
    <section role="dialog" aria-modal="true" aria-labelledby="evaluation-title" className="flex max-h-[92dvh] w-full max-w-[780px] flex-col overflow-hidden rounded-t-[22px] bg-[#fbfcfe] shadow-2xl sm:rounded-[22px]">
      <div className="flex items-start justify-between border-b border-slate-200 bg-white px-5 py-5 sm:px-7"><div className="flex items-start gap-3"><span className="flex h-10 w-10 items-center justify-center rounded-xl bg-blue-50 text-blue-600"><BarChart3 size={19}/></span><div><h2 id="evaluation-title" className="text-lg font-semibold tracking-tight">Evaluation</h2><p className="mt-0.5 text-sm text-slate-500">Measure retrieval and answer quality</p></div></div><button type="button" onClick={onClose} aria-label="Close evaluation" className="rounded-lg p-2 text-slate-400 hover:bg-slate-100 hover:text-slate-700"><X size={19}/></button></div>
      <div className="flex-1 overflow-y-auto px-5 py-6 sm:px-7">
        <div className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-white p-4 sm:flex-row sm:items-end sm:justify-between"><div><h3 className="text-sm font-semibold text-slate-800">Run an evaluation</h3><p className="mt-1 max-w-md text-sm leading-6 text-slate-500">All 150 dataset questions will run using your configured AI providers. API charges may apply.</p></div><button type="button" onClick={run} disabled={submitting || state?.status === "running"} className="inline-flex h-10 shrink-0 items-center gap-2 rounded-lg bg-blue-600 px-4 text-sm font-semibold text-white hover:bg-blue-700 disabled:opacity-50">{submitting || state?.status === "running" ? <LoaderCircle className="animate-spin" size={15}/> : <Play size={15}/>} Run all questions</button></div>
        {state?.status === "running" && <div role="status" className="mt-5 rounded-xl bg-blue-50 px-4 py-3 text-sm text-blue-700">Evaluation in progress · {state.completed} of {state.total} questions processed</div>}
        {(error || state?.error) && <div role="alert" className="mt-5 flex gap-2 rounded-xl bg-red-50 px-4 py-3 text-sm text-red-700"><AlertCircle size={17} className="shrink-0"/>{error || state?.error}</div>}
        {!state && !error && <div className="py-20 text-center text-sm text-slate-400">Loading evaluation…</div>}
        {state && !result && state.status !== "running" && <div className="py-16 text-center"><div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-slate-100 text-slate-400"><BarChart3 size={22}/></div><h3 className="mt-4 text-sm font-semibold text-slate-700">No evaluation results yet</h3><p className="mx-auto mt-1 max-w-sm text-sm leading-6 text-slate-500">Run a set of questions to see how retrieval and answers perform.</p></div>}
        {result && <div className="mt-7"><div className="flex flex-wrap items-end justify-between gap-2"><div><p className="text-xs font-semibold uppercase tracking-[0.11em] text-slate-400">{resultLabel}</p><h3 className="mt-1 text-base font-semibold text-slate-800">Evaluation summary</h3></div><p className="text-xs text-slate-500">{result.duration_seconds.toFixed(1)}s</p></div>
          <p className="mt-1 text-xs text-slate-400">Dataset: {result.dataset.name} · {new Date(result.created_at).toLocaleString()}</p>
          <p className="mt-2 text-sm text-slate-600">{attempted} / {result.dataset.total_questions} attempted · {succeeded} succeeded · {failed} failed</p>
          {incomplete && <div role="status" className="mt-3 rounded-xl bg-amber-50 px-4 py-3 text-sm leading-6 text-amber-800">Incomplete evaluation. {attempted < result.dataset.total_questions && `${result.dataset.total_questions - attempted} questions were not attempted. `}{failed > 0 && `${failed} questions failed. `}Summary scores include successful questions only.</div>}
          {result.summary && <div className="mt-4 grid gap-3 sm:grid-cols-2">{metricDescriptions.map(metric => { const value = result.summary![metric.key]; return <div key={metric.key} className="rounded-xl border border-slate-200 bg-white p-4"><div className="flex items-center justify-between gap-2"><span className="text-sm font-semibold text-slate-700">{metric.label}</span><span className="text-sm font-semibold tabular-nums text-blue-700">{value.toFixed(metric.max === 100 ? 0 : 2)}{metric.suffix}</span></div><div className="mt-3 h-1.5 overflow-hidden rounded-full bg-slate-100"><div className="h-full rounded-full bg-blue-500" style={{width: `${Math.max(0, Math.min(100, value / metric.max * 100))}%`}}/></div><p className="mt-2 text-xs text-slate-400">{metric.description}</p></div>; })}</div>}
          <div className="mb-3 mt-7 flex items-baseline justify-between"><h3 className="text-base font-semibold text-slate-800">Question results</h3><span className="text-xs text-slate-400">Expand for details</span></div><div className="space-y-2">{result.cases.map(item => <Case key={item.index} item={item}/>)}</div>
        </div>}
      </div>
    </section>
  </div>;
}
