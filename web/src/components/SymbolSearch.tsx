import { useMemo, useRef, useState } from "react";
import { qs, useApi } from "../api";
import { useSettings } from "../settings";

type Sym = { symbol: string; name: string; held: boolean; exch?: string };

/** Type-to-search over every NSE- and BSE-listed company; holdings listed first. */
export function SymbolSearch(props: { value?: string; onPick: (s: string) => void; placeholder?: string; heldOnly?: boolean }) {
  const { source } = useSettings();
  const { data } = useApi<Sym[]>(`/api/symbols${qs({ source })}`);
  const [q, setQ] = useState("");
  const [open, setOpen] = useState(false);
  const [hl, setHl] = useState(0);
  const box = useRef<HTMLInputElement>(null);

  const list = useMemo(() => {
    const all = (data ?? []).filter((s) => !props.heldOnly || s.held);
    const t = q.trim().toUpperCase();
    if (!t) return all.slice(0, 40);
    const starts = all.filter((s) => s.symbol.startsWith(t));
    const rest = all.filter((s) => !s.symbol.startsWith(t) && (s.symbol.includes(t) || s.name.toUpperCase().includes(t)));
    return [...starts, ...rest].slice(0, 40);
  }, [data, q, props.heldOnly]);

  const pick = (s: string) => {
    props.onPick(s);
    setQ("");
    setOpen(false);
    box.current?.blur();
  };

  return (
    <div className="combo">
      <input
        ref={box}
        className="input"
        value={open ? q : props.value ?? ""}
        placeholder={props.placeholder ?? "Search NSE/BSE symbol or company"}
        onFocus={() => {
          setOpen(true);
          setQ("");
          setHl(0);
        }}
        onBlur={() => setTimeout(() => setOpen(false), 150)}
        onChange={(e) => {
          setQ(e.target.value);
          setHl(0);
        }}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown") setHl((h) => Math.min(h + 1, list.length - 1));
          else if (e.key === "ArrowUp") setHl((h) => Math.max(h - 1, 0));
          else if (e.key === "Enter") {
            const t = list[hl]?.symbol ?? q.trim().toUpperCase();
            if (t) pick(t);
          } else if (e.key === "Escape") box.current?.blur();
        }}
        aria-label="Search stocks"
      />
      {open && list.length > 0 && (
        <div className="combo-list" role="listbox">
          {list.map((s, i) => (
            <button key={s.symbol} className={i === hl ? "hl" : ""} onMouseDown={(e) => e.preventDefault()} onClick={() => pick(s.symbol)}>
              <span className="sym">{s.symbol}</span>
              <span className="nm">{s.name}</span>
              <span className="tag" style={{ marginLeft: "auto" }}>{s.held ? "Held" : s.exch ?? "NSE"}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
