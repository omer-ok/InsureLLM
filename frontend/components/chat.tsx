"use client";

import { useEffect, useRef, useState } from "react";
import { ArrowUp, BarChart3, Check, Copy, MessageSquarePlus, Sparkles, ShieldCheck } from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { api, type ChatResponse, type Message } from "@/lib/types";
import Sources from "./sources";
import Evaluation from "./evaluation";

const suggestions = [
  { label: "The company", question: "When was Insurellm founded?" },
  { label: "Our products", question: "What products does Insurellm offer?" },
  { label: "Claims", question: "What does Claimllm do?" },
  { label: "Locations", question: "Where are Insurellm’s offices?" },
];

function AssistantMessage({ message }: { message: Message }) {
  const [copied, setCopied] = useState(false);
  async function copy() {
    try { await navigator.clipboard.writeText(message.content); setCopied(true); window.setTimeout(() => setCopied(false), 1800); }
    catch { setCopied(false); }
  }
  return <div className="message-row flex gap-4 py-6 sm:gap-5">
    <div className="assistant-avatar mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl"><ShieldCheck size={19} strokeWidth={1.8}/></div>
    <div className="min-w-0 flex-1">
      <div className="mb-2 text-sm font-semibold text-ink">InsureLLM <span className="ml-1.5 font-normal text-slate-400">Assistant</span></div>
      <div className="prose prose-slate max-w-none break-words text-[15px] leading-7 prose-headings:text-ink prose-a:text-blue-600 prose-table:block prose-table:overflow-x-auto"><ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown></div>
      <Sources sources={message.sources ?? []}/>
      <button type="button" onClick={copy} className="mt-3 inline-flex items-center gap-1.5 rounded-md py-1 text-xs text-slate-500 hover:text-blue-700" aria-label="Copy answer">{copied ? <Check size={14}/> : <Copy size={14}/>} {copied ? "Copied" : "Copy answer"}</button>
    </div>
  </div>;
}

export default function Chat() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [failedQuestion, setFailedQuestion] = useState<string | null>(null);
  const [evaluationOpen, setEvaluationOpen] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const activeRef = useRef<AbortController | null>(null);
  const messagesRef = useRef<Message[]>([]);
  useEffect(() => { messagesRef.current = messages; }, [messages]);
  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages, loading, error]);
  useEffect(() => () => activeRef.current?.abort(), []);
  function clear() {
    activeRef.current?.abort(); activeRef.current = null;
    messagesRef.current = []; setMessages([]); setInput(""); setLoading(false); setError(null); setFailedQuestion(null);
    inputRef.current?.focus();
  }
  async function send(question: string, retry = false) {
    const text = question.trim();
    if (!text || loading) return;
    const current = messagesRef.current;
    const history = ((retry || failedQuestion) && current.at(-1)?.role === "user" ? current.slice(0, -1) : current).map(({ role, content }) => ({ role, content }));
    if (!retry) {
      const next: Message[] = [...current, { id: crypto.randomUUID(), role: "user", content: text }];
      messagesRef.current = next; setMessages(next);
    }
    setInput(""); if (inputRef.current) inputRef.current.style.height = "auto"; setLoading(true); setError(null); setFailedQuestion(null);
    const controller = new AbortController(); activeRef.current = controller;
    try {
      const result = await api<ChatResponse>("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: text, history }), signal: controller.signal });
      if (controller.signal.aborted) return;
      const next: Message[] = [...messagesRef.current, { id: crypto.randomUUID(), role: "assistant", content: result.answer, sources: result.sources }];
      messagesRef.current = next; setMessages(next);
    } catch (err) {
      if (!controller.signal.aborted) { setError(err instanceof Error ? err.message : "Unable to generate an answer."); setFailedQuestion(text); }
    } finally {
      if (activeRef.current === controller) { activeRef.current = null; setLoading(false); }
    }
  }
  return <div className="flex h-[100dvh] flex-col bg-[#fbfcfe] text-ink">
    <header className="z-10 flex h-[72px] shrink-0 items-center justify-between border-b border-slate-200/80 bg-white px-4 sm:px-8">
      <div className="flex items-center gap-3"><div className="brand-mark"><ShieldCheck size={20} strokeWidth={1.8}/></div><div><div className="text-[16px] font-bold leading-5 tracking-[-0.03em]">InsureLLM<span className="text-blue-500">.</span></div><div className="mt-0.5 text-[10px] font-bold uppercase tracking-[0.13em] text-slate-400">Knowledge assistant</div></div></div>
      <div className="flex items-center gap-1 sm:gap-3"><button type="button" onClick={() => setEvaluationOpen(true)} className="header-button"><BarChart3 size={17}/><span>Evaluation</span></button><span className="mx-1 hidden h-6 w-px bg-slate-200 sm:block"/><button type="button" onClick={clear} className="header-button" aria-label="Start a new chat"><MessageSquarePlus size={17}/><span className="hidden sm:inline">New chat</span></button></div>
    </header>
    <main className="min-h-0 flex-1 overflow-y-auto" aria-label="Conversation" aria-live="polite">
      {messages.length === 0 ? <div className="welcome mx-auto flex min-h-full max-w-[780px] flex-col justify-center px-5 pb-10 pt-14 sm:px-8">
        <div className="welcome-icon mb-7"><Sparkles size={24} strokeWidth={1.7}/></div>
        <p className="mb-3 text-xs font-bold uppercase tracking-[0.15em] text-blue-600">Your company knowledge, connected</p>
        <h1 className="text-[34px] font-semibold leading-[1.14] tracking-[-0.045em] text-[#1d2836] sm:text-[46px]">How can I help you<br className="hidden sm:block"/> today?</h1>
        <p className="mt-4 max-w-[570px] text-[16px] leading-7 text-slate-500">Ask about InsureLLM, our products, people, and more. Answers are informed by our company knowledge base.</p>
        <div className="mt-10 flex items-center gap-3"><span className="text-xs font-semibold uppercase tracking-[0.1em] text-slate-400">Try asking</span><span className="h-px flex-1 bg-slate-200"/></div>
        <div className="mt-4 grid gap-3 sm:grid-cols-2">{suggestions.map(({label, question}) => <button key={question} type="button" onClick={() => send(question)} className="suggestion text-left"><span className="block text-xs font-semibold text-blue-600">{label}</span><span className="mt-1.5 block text-sm font-medium leading-5 text-slate-700">{question}</span></button>)}</div>
      </div> : <div className="mx-auto max-w-[780px] px-5 pb-6 pt-5 sm:px-8">
        {messages.map(message => message.role === "user" ? <div key={message.id} className="flex justify-end py-5"><div className="max-w-[88%] whitespace-pre-wrap rounded-[20px] rounded-tr-md bg-[#edf3fc] px-5 py-3.5 text-[15px] leading-7 text-[#293c56]">{message.content}</div></div> : <AssistantMessage key={message.id} message={message}/>)}
        {loading && <div className="flex items-start gap-4 py-6"><div className="assistant-avatar flex h-9 w-9 shrink-0 items-center justify-center rounded-xl"><ShieldCheck size={19}/></div><div><div className="text-sm font-semibold">InsureLLM <span className="ml-1.5 font-normal text-slate-400">Assistant</span></div><div className="mt-3 flex items-center gap-2 text-sm text-slate-500"><span className="thinking-dots"><i/><i/><i/></span> Searching company knowledge</div></div></div>}
        {error && <div role="alert" className="my-4 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm leading-6 text-red-800">{error} {failedQuestion && <button className="ml-1 font-semibold underline" type="button" onClick={() => send(failedQuestion, true)}>Try again</button>}</div>}
        <div ref={bottomRef}/>
      </div>}
    </main>
    <div className="composer-wrap shrink-0 px-4 pb-3 pt-3 sm:px-8 sm:pb-4"><div className="mx-auto max-w-[716px]">
      <form onSubmit={event => { event.preventDefault(); void send(input); }} className="composer flex items-end gap-3 rounded-[18px] border border-slate-200 bg-white p-2.5 pl-4">
        <label htmlFor="question" className="sr-only">Ask a question</label><textarea ref={inputRef} id="question" rows={1} value={input} disabled={loading} onChange={event => { setInput(event.target.value); event.target.style.height = "auto"; event.target.style.height = `${Math.min(event.target.scrollHeight, 140)}px`; }} onKeyDown={event => { if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); void send(input); } }} placeholder="Ask anything about InsureLLM..." className="max-h-[140px] min-h-[42px] flex-1 resize-none bg-transparent py-2.5 text-[15px] leading-6 text-ink outline-none placeholder:text-slate-400 disabled:opacity-60"/>
        <button type="submit" disabled={!input.trim() || loading} aria-label="Send message" className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-blue-600 text-white transition hover:bg-blue-700 disabled:bg-slate-200 disabled:text-slate-400"><ArrowUp size={20}/></button>
      </form><p className="mt-2.5 text-center text-xs text-slate-400">Answers are based on company documents. Please verify important details.</p>
    </div></div>
    {evaluationOpen && <Evaluation onClose={() => setEvaluationOpen(false)}/>}
  </div>;
}
