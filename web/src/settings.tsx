import { createContext, ReactNode, useContext, useEffect, useMemo, useState } from "react";

export type Settings = {
  source: "mock" | "kite" | "angel";
  slab: number;
  profile: string;
  theme: "dark" | "light";
};

const DEFAULTS: Settings = { source: "kite", slab: 30, profile: "Balanced", theme: "dark" };
const KEY = "portfolio-lens-settings";

function loadSettings(): Settings {
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) {
      const saved = JSON.parse(raw);
      // v2: live Zerodha became the default; move older saved settings off the simulated account once.
      if (!saved.v) saved.source = "kite";
      return { ...DEFAULTS, ...saved };
    }
  } catch {
    /* storage unavailable */
  }
  return DEFAULTS;
}

type Ctx = Settings & { set: (patch: Partial<Settings>) => void; q: Record<string, string | number> };
const SettingsContext = createContext<Ctx | null>(null);

export function SettingsProvider({ children }: { children: ReactNode }) {
  const [s, setS] = useState<Settings>(loadSettings);
  useEffect(() => {
    try {
      localStorage.setItem(KEY, JSON.stringify({ ...s, v: 2 }));
    } catch {
      /* ignore */
    }
    document.documentElement.dataset.theme = s.theme;
  }, [s]);
  const value = useMemo<Ctx>(
    () => ({
      ...s,
      set: (patch) => setS((prev) => ({ ...prev, ...patch })),
      q: { source: s.source, slab: s.slab, profile: s.profile },
    }),
    [s],
  );
  return <SettingsContext.Provider value={value}>{children}</SettingsContext.Provider>;
}

export function useSettings() {
  const c = useContext(SettingsContext);
  if (!c) throw new Error("useSettings outside provider");
  return c;
}

/** Colours for charts (Recharts needs literal values, not CSS variables). */
export function usePalette() {
  const { theme } = useSettings();
  return theme === "light"
    ? { text: "#12161b", muted: "#5c6470", faint: "#8d949e", grid: "#e8ebef", panel: "#ffffff", border: "#cfd4db",
        blue: "#2563eb", orange: "#ea580c", teal: "#0d9488", up: "#15803d", down: "#dc2626", warn: "#b45309",
        series: ["#2563eb", "#0d9488", "#7c3aed", "#db2777", "#65a30d", "#0891b2"] }
    : { text: "#e4e7eb", muted: "#8b939e", faint: "#5d6570", grid: "#1c222a", panel: "#12161b", border: "#2e3743",
        blue: "#3b82f6", orange: "#f97316", teal: "#14b8a6", up: "#22c55e", down: "#ef4444", warn: "#eab308",
        series: ["#3b82f6", "#14b8a6", "#a78bfa", "#f472b6", "#a3e635", "#22d3ee"] };
}
