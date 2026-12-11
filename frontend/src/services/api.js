const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export function apiUrl(path) {
  if (!path) return path;
  return `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
}

export async function fetchHealth() {
  const res = await fetch(apiUrl("/api/health"));
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function fetchModelsStatus() {
  const res = await fetch(apiUrl("/api/models/status"));
  if (!res.ok) throw new Error(`Model status failed (${res.status})`);
  return res.json();
}

export async function fetchVocabulary() {
  const res = await fetch(apiUrl("/api/vocabulary"));
  if (!res.ok) throw new Error(`Vocabulary fetch failed (${res.status})`);
  return res.json();
}

export async function fetchConfig() {
  const res = await fetch(apiUrl("/api/config"));
  if (!res.ok) throw new Error(`Config fetch failed (${res.status})`);
  return res.json();
}

export async function requestTranslation(glosses) {
  const res = await fetch(apiUrl("/api/translate"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ glosses })
  });
  if (!res.ok) throw new Error(`Translation request failed (${res.status})`);
  return res.json();
}

export function buildWebSocketUrl() {
  const configured = import.meta.env.VITE_WS_BASE_URL;
  if (configured) {
    return `${configured.replace(/\/$/, "")}/ws/recognition`;
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/recognition`;
}
