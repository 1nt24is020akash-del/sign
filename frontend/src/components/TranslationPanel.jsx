import React, { useState } from "react";

export default function TranslationPanel({
  translatedText,
  committedTokens,
  provisionalGlosses,
  confidence,
  speech,
  onCopy,
  onClear,
  onUndo,
  onOpenFullscreen
}) {
  const [copied, setCopied] = useState(false);

  const handleCopyClick = async () => {
    const ok = await onCopy();
    if (ok) {
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    }
  };

  return (
    <section className="card" aria-label="Translation output">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.75rem" }}>
        <h2 className="section-title" style={{ margin: 0 }}>Translation Output</h2>
        {confidence !== null && confidence !== undefined && (
          <span className="muted" style={{ fontSize: "0.85rem" }}>
            Confidence: {Math.round(confidence * 100)}%
          </span>
        )}
      </div>

      <div>
        <div className="muted" style={{ fontSize: "0.85rem", marginBottom: "0.35rem" }}>
          Recognised message (committed text)
        </div>
        <div className="output-box" aria-live="polite">
          {translatedText || (
            <span className="muted" style={{ fontWeight: 400, fontSize: "0.98rem" }}>
              Committed signs and fingerspelled words will appear here for your communication partner.
            </span>
          )}
        </div>
      </div>

      <div style={{ marginTop: "0.95rem" }}>
        <div className="muted" style={{ fontSize: "0.85rem" }}>
          Gloss sequence (continuous + fingerspelling)
        </div>
        <div className="gloss-chip-row">
          {committedTokens.map((tok, idx) => (
            <span
              key={`${tok.value}-${idx}`}
              className={`gloss-chip ${tok.source === "fingerspelling" ? "fingerspelling" : ""}`}
              title={`Source: ${tok.source}`}
            >
              {tok.value}
            </span>
          ))}
          {provisionalGlosses.map((g, idx) => (
            <span key={`prov-${g}-${idx}`} className="gloss-chip provisional" title="Provisional (uncommitted)">
              {g} (provisional)
            </span>
          ))}
          {committedTokens.length === 0 && provisionalGlosses.length === 0 && (
            <span className="muted" style={{ fontSize: "0.88rem" }}>No glosses recognised yet.</span>
          )}
        </div>
      </div>

      <div className="control-row">
        <button
          type="button"
          className="btn btn-secondary"
          disabled={!translatedText}
          onClick={handleCopyClick}
        >
          {copied ? "Copied!" : "Copy"}
        </button>
        <button
          type="button"
          className="btn btn-secondary"
          disabled={committedTokens.length === 0}
          onClick={onUndo}
        >
          Undo
        </button>
        <button
          type="button"
          className="btn btn-secondary"
          disabled={!translatedText && committedTokens.length === 0 && provisionalGlosses.length === 0}
          onClick={onClear}
        >
          Clear
        </button>
        <button
          type="button"
          className="btn btn-teal"
          disabled={!speech.supported || !translatedText}
          onClick={() => speech.speak(translatedText)}
        >
          Speak
        </button>
        {speech.speaking && (
          <button type="button" className="btn btn-danger" onClick={speech.stop}>
            Stop Speaking
          </button>
        )}
        <button
          type="button"
          className="btn btn-primary"
          disabled={!translatedText}
          onClick={onOpenFullscreen}
        >
          Full Screen
        </button>
      </div>

      {speech.supported ? (
        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.85rem", marginTop: "0.9rem", alignItems: "center", fontSize: "0.85rem" }}>
          <label style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem" }}>
            <span>Voice:</span>
            <select
              value={speech.selectedVoiceUri}
              onChange={(e) => speech.setSelectedVoiceUri(e.target.value)}
              style={{ padding: "0.25rem 0.4rem", borderRadius: "6px", border: "1px solid var(--border-strong)", maxWidth: "210px" }}
            >
              {speech.voices.map((v) => (
                <option key={v.voiceURI} value={v.voiceURI}>
                  {v.name} ({v.lang})
                </option>
              ))}
            </select>
          </label>
          <label style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem" }}>
            <span>Rate ({speech.rate.toFixed(1)}x):</span>
            <input
              type="range"
              min="0.6"
              max="1.5"
              step="0.1"
              value={speech.rate}
              onChange={(e) => speech.setRate(parseFloat(e.target.value))}
            />
          </label>
        </div>
      ) : (
        <p className="muted" style={{ fontSize: "0.84rem", marginTop: "0.75rem", marginBottom: 0 }}>
          Browser Speech Synthesis API is unavailable in this browser; text output remains active.
        </p>
      )}
    </section>
  );
}
