import { useEffect, useRef, useState } from "react";
import { qs, useApi } from "../api";
import { Alert, FactCheck, Md, Panel } from "../components/ui";
import { useSettings } from "../settings";
import type { Check } from "../types";

type Source = {
  id: string; text: string; title?: string | null; symbol?: string | null; type?: string | null; source?: string | null;
  exchange?: string | null; date?: string | null; link?: string | null; sentiment?: string | null; score?: number | null; model?: string | null;
};
type Msg = { role: "user" | "assistant"; content: string; check?: Check; steps?: string[]; sources?: Source[]; model?: string | null };
type Meta = { configured: boolean; model: string; symbols: string[]; specialists?: Record<string, string>; embedder?: string };
let store: Msg[] = []; // survives page switches within the session

const SUGGESTIONS = [
  "How is my portfolio doing, and which holding worries you most?",
  "Should I sell YESBANK? What do the latest filings and news say?",
  "Compare HDFCBANK and ICICIBANK on valuation and risk",
  "How are NIFTY and SENSEX doing, and what does it mean for my stocks?",
  "What are retail investors saying about SUZLON, and does the news agree?",
  "What tax do I pay if I sell a share after 8 months at a profit?",
];
const SEP = "\x1e";
const STEP = "\x1f";
const TYPE: Record<string, string> = {
  news: "News", macro: "Market news", filing: "Filing", results: "Results", price: "Price", analyst: "Analysts",
  social: "Retail post", profile: "Profile", fundamentals: "Scorecard", knowledge: "Reference",
};

/** Split the raw stream into steps (\x1f…\x1f) and answer text. */
function parse(raw: string) {
  const [body, check, extra] = raw.split(SEP);
  const steps: string[] = [];
  const text = body.replace(new RegExp(`${STEP}([^${STEP}]*)${STEP}`, "g"), (_, s: string) => { steps.push(s); return ""; });
  return { text: text.split(STEP)[0], steps, check, extra };
}

function Sources({ items, answer }: { items: Source[]; answer: string }) {
  const cited = new Set(Array.from(answer.matchAll(/S(\d+)/g)).map((m) => `S${m[1]}`));
  const shown = items.filter((s) => cited.has(s.id));
  const list = shown.length ? shown : items.slice(0, 5);
  if (!list.length) return null;
  return (
    <details className="disc" style={{ marginTop: 8 }}>
      <summary className="small">{shown.length ? `Sources cited (${shown.length})` : `Evidence retrieved (${list.length})`}</summary>
      <ol className="small" style={{ margin: "6px 0 0", paddingLeft: 18, display: "grid", gap: 6 }}>
        {list.map((s) => (
          <li key={s.id} value={Number(s.id.slice(1))}>
            <span className="strong">[{s.id}]</span>{" "}
            <span className="tag">{TYPE[s.type ?? ""] ?? s.type}</span>{" "}
            {s.symbol && <span className="tag">{s.symbol}</span>}{" "}
            {s.exchange && <span className="tag">{s.exchange}</span>}{" "}
            {s.link ? <a href={s.link} target="_blank" rel="noreferrer">{s.title ?? s.text.slice(0, 160)}</a> : <span>{s.title ? `${s.title}: ` : ""}{s.text.slice(0, 200)}</span>}
            <div className="faint">
              {[s.source, s.date, s.sentiment && s.score != null ? `${s.sentiment} ${s.score >= 0 ? "+" : ""}${s.score.toFixed(2)} · ${(s.model ?? "").split("/").pop()}` : null].filter(Boolean).join(" · ")}
            </div>
          </li>
        ))}
      </ol>
    </details>
  );
}

export default function Chat() {
  const { source, slab, profile } = useSettings();
  const { data: meta } = useApi<Meta>(`/api/chat/meta${qs({ source })}`);
  const [msgs, setMsgs] = useState<Msg[]>(store);
  const [input, setInput] = useState("");
  const [focus, setFocus] = useState("");
  const [busy, setBusy] = useState(false);
  const log = useRef<HTMLDivElement>(null);

  useEffect(() => { store = msgs; }, [msgs]);
  useEffect(() => { log.current?.scrollTo({ top: log.current.scrollHeight }); }, [msgs]);

  const ask = async (question: string) => {
    question = question.trim();
    if (!question || busy) return;
    const history = msgs.map(({ role, content }) => ({ role, content }));
    setMsgs((m) => [...m, { role: "user", content: question }, { role: "assistant", content: "", steps: [] }]);
    setInput("");
    setBusy(true);
    const update = (p: Partial<Msg>) => setMsgs((m) => [...m.slice(0, -1), { ...m[m.length - 1], ...p }]);
    try {
      const r = await fetch(`/api/chat${qs({ source, slab, profile })}`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, history, focus: focus || null }),
      });
      if (!r.ok || !r.body) throw new Error(`${r.status} ${r.statusText}`);
      const reader = r.body.getReader();
      const dec = new TextDecoder();
      let raw = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        raw += dec.decode(value, { stream: true });
        const p = parse(raw);
        update({ content: p.text, steps: p.steps });
      }
      const p = parse(raw);
      const extra = p.extra ? (JSON.parse(p.extra) as { sources: Source[]; model: string | null }) : null;
      update({ content: p.text, steps: p.steps, check: p.check ? (JSON.parse(p.check) as Check) : undefined,
               sources: extra?.sources ?? [], model: extra?.model ?? null });
    } catch (e) {
      update({ content: `Couldn't get an answer: ${(e as Error).message}` });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1>Ask AI</h1>
        </div>
        <div className="field" style={{ minWidth: 200 }}>
          <label>Focus on</label>
          <select className="select" value={focus} onChange={(e) => setFocus(e.target.value)}>
            <option value="">Whole portfolio</option>
            {meta?.symbols.map((s) => <option key={s}>{s}</option>)}
          </select>
        </div>
      </div>
      {meta && !meta.configured && <Alert kind="warn">Add GROQ_API_KEY to the .env file to turn on the AI assistant. Until then it answers a few questions from simple rules.</Alert>}

      <Panel flush>
        <div className="chat">
          <div className="chat-log" ref={log}>
            {msgs.length === 0 && (
              <div className="stack" style={{ gap: 10 }}>
                <span className="small muted">Try one of these</span>
                <div className="chips">{SUGGESTIONS.map((s) => <button key={s} className="chip" onClick={() => ask(s)}>{s}</button>)}</div>
              </div>
            )}
            {msgs.map((m, i) => (
              <div key={i} className={`msg ${m.role}`}>
                {m.role === "assistant" && <div className="who">Lens{m.model ? ` · ${m.model.split("/").pop()}` : ""}</div>}
                {m.role === "assistant" && m.steps && m.steps.length > 0 && (
                  <ul className="small faint" style={{ margin: "0 0 6px", paddingLeft: 16 }}>
                    {m.steps.map((s, j) => (
                      <li key={j}>{s}{busy && i === msgs.length - 1 && !m.content && j === m.steps!.length - 1 && <> <span className="spinner" /></>}</li>
                    ))}
                  </ul>
                )}
                {m.role === "assistant" ? (m.content ? <Md>{m.content}</Md> : !m.steps?.length && <div className="row small muted"><span className="spinner" /> Thinking</div>) : <span>{m.content}</span>}
                {m.check && <div style={{ marginTop: 8 }}><FactCheck check={m.check} /></div>}
                {m.role === "assistant" && m.sources && m.sources.length > 0 && <Sources items={m.sources} answer={m.content} />}
              </div>
            ))}
          </div>
          <div className="chat-input">
            <textarea rows={1} value={input} placeholder="e.g. Is Tata Motors cheaper than Maruti? What did my banks file this week?"
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(input); } }} />
            <button className="btn primary" onClick={() => ask(input)} disabled={busy || !input.trim()}>Send</button>
            {msgs.length > 0 && <button className="btn ghost" onClick={() => setMsgs([])} disabled={busy}>Clear</button>}
          </div>
        </div>
      </Panel>
    </div>
  );
}
