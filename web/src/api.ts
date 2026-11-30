import { useCallback, useEffect, useRef, useState } from "react";

const memo = new Map<string, unknown>();

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function parse(r: Response) {
  if (r.ok) return r.json();
  let detail = `${r.status} ${r.statusText}`;
  try {
    const j = await r.json();
    if (j?.detail) detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
  } catch {
    /* not JSON */
  }
  throw new ApiError(detail, r.status);
}

export async function get<T>(url: string): Promise<T> {
  const data = (await parse(await fetch(url))) as T;
  memo.set(url, data);
  return data;
}

export async function post<T>(url: string, body?: unknown): Promise<T> {
  const r = await fetch(url, {
    method: "POST",
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  return (await parse(r)) as T;
}

export function clearMemo() {
  memo.clear();
}

export function forget(prefix: string) {
  for (const k of [...memo.keys()]) if (k.startsWith(prefix)) memo.delete(k);
}

export function qs(params: Record<string, string | number | boolean | undefined | null>): string {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== null && v !== "") p.set(k, String(v));
  const s = p.toString();
  return s ? `?${s}` : "";
}

/** GET with an in-memory cache so revisiting a page is instant. url=null skips. */
export function useApi<T>(url: string | null) {
  const [data, setData] = useState<T | undefined>(() => (url ? (memo.get(url) as T | undefined) : undefined));
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(!!url && !memo.has(url));
  const current = useRef(url);

  const load = useCallback(
    async (force = false) => {
      if (!url) return;
      current.current = url;
      if (!force && memo.has(url)) {
        setData(memo.get(url) as T);
        setLoading(false);
        setError(null);
        return;
      }
      setLoading(true);
      setError(null);
      try {
        const d = await get<T>(url);
        if (current.current === url) setData(d);
      } catch (e) {
        if (current.current === url) setError((e as Error).message);
      } finally {
        if (current.current === url) setLoading(false);
      }
    },
    [url],
  );

  useEffect(() => {
    if (url && memo.has(url)) setData(memo.get(url) as T);
    else setData(undefined);
    load();
  }, [url, load]);

  return { data, error, loading, reload: () => load(true), setData };
}
