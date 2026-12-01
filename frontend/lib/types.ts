export type Source = { content: string; metadata: Record<string, unknown> };
export type Role = "user" | "assistant";
export type Message = { id: string; role: Role; content: string; sources?: Source[] };
export type ChatResponse = { answer: string; sources: Source[] };
export type RetrievalMetrics = { mrr: number; ndcg: number; keyword_coverage: number; keywords_found: number; total_keywords: number };
export type AnswerMetrics = { feedback: string; accuracy: number; completeness: number; relevance: number };
export type EvaluationCase = { index: number; question: string; category: string; keywords: string[]; reference_answer: string; generated_answer: string | null; sources: Source[]; retrieval: RetrievalMetrics | null; answer: AnswerMetrics | null; error: string | null };
export type EvaluationResult = { created_at: string; duration_seconds: number; dataset: { name: string; total_questions: number; evaluated_questions: number }; summary: { mrr: number; ndcg: number; keyword_coverage: number; accuracy: number; completeness: number; relevance: number } | null; cases: EvaluationCase[] };
export type EvaluationStatus = { status: "idle" | "running" | "complete" | "error"; completed: number; total: number; error: string | null; result: EvaluationResult | null };

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try { response = await fetch(path, init); }
  catch { throw new Error("Could not connect to the server. Please check that the API is running."); }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : "The request failed. Check that the Python API is running, then try again.";
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}
