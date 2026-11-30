import { useEffect, useState } from "react";

/** Tiny hash router: #/peers/YESBANK -> ["peers", "YESBANK"] */
function parse(): string[] {
  const h = window.location.hash.replace(/^#\/?/, "");
  return h ? h.split("/").map(decodeURIComponent) : ["overview"];
}

export function useRoute(): string[] {
  const [r, setR] = useState(parse);
  useEffect(() => {
    const on = () => {
      setR(parse());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return r;
}

export function go(...parts: string[]) {
  window.location.hash = "/" + parts.filter(Boolean).map(encodeURIComponent).join("/");
}

export const href = (...parts: string[]) => "#/" + parts.filter(Boolean).map(encodeURIComponent).join("/");
