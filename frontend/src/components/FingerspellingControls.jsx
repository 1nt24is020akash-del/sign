import React, { useState } from "react";
import { apiUrl } from "../services/api";

const ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");

export default function FingerspellingControls({
  pendingPrediction,
  confirmedLetters,
  practiceLetter,
  onSelectPracticeLetter,
  onConfirmLetter,
  onRejectLetter,
  onBackspace,
  onClearWord,
  onCompleteWord,
  onInsertSpace
}) {
  const [showReferenceStrip, setShowReferenceStrip] = useState(Boolean(practiceLetter));
  const currentWord = confirmedLetters.join("");
  const isLowConf = Boolean(pendingPrediction?.is_low_confidence);

  return (
    <section
      className="card"
      style={{ marginTop: "1rem", borderLeft: "4px solid var(--teal-600)" }}
      aria-label="Fingerspelling confirmation controls"
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.65rem" }}>
        <h3 style={{ margin: 0, fontSize: "1.05rem" }}>
          Adaptive Fingerspelling Fallback (User-Confirmed)
        </h3>
        <button
          type="button"
          className="btn btn-secondary"
          style={{ padding: "0.3rem 0.65rem", fontSize: "0.82rem" }}
          onClick={() => setShowReferenceStrip((v) => !v)}
        >
          {showReferenceStrip ? "Hide A–Z Reference" : "Show A–Z ISL Reference"}
        </button>
      </div>

      {showReferenceStrip && (
        <div
          style={{
            marginBottom: "0.85rem",
            padding: "0.65rem",
            borderRadius: "10px",
            border: "1px solid var(--border-subtle)",
            background: "#f8fafc"
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.5rem" }}>
            <span className="muted" style={{ fontSize: "0.82rem" }}>
              Select a verified RealSign ISL letter to inspect its two-handed/one-handed posture:
            </span>
            <select
              aria-label="Select ISL alphabet reference letter"
              value={practiceLetter || "A"}
              onChange={(e) => onSelectPracticeLetter?.(e.target.value)}
              style={{ padding: "0.25rem 0.5rem", borderRadius: "6px", border: "1px solid var(--border-strong)" }}
            >
              {ALPHABET.map((ch) => (
                <option key={ch} value={ch}>Letter {ch}</option>
              ))}
            </select>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: "0.85rem" }}>
            <img
              src={apiUrl(`/api/media/alphabet/${practiceLetter || "A"}`)}
              alt={`ISL fingerspelling reference for ${practiceLetter || "A"}`}
              onError={(e) => {
                e.currentTarget.style.display = "none";
              }}
              style={{ width: "88px", height: "88px", objectFit: "cover", borderRadius: "8px", border: "1px solid var(--border-subtle)" }}
            />
            <div className="muted" style={{ fontSize: "0.84rem" }}>
              <strong>Target: {practiceLetter || "A"}</strong> — Keep both hands visible inside the frame when signing two-handed ISL letters.
            </div>
          </div>
        </div>
      )}

      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: "1rem",
          alignItems: "center",
          justifyContent: "space-between",
          background: isLowConf ? "var(--warn-bg)" : "#f8fafc",
          border: `1px solid ${isLowConf ? "#fcd34d" : "var(--border-subtle)"}`,
          borderRadius: "10px",
          padding: "0.85rem 1rem"
        }}
      >
        <div>
          <div className="muted" style={{ fontSize: "0.83rem" }}>Current predicted letter</div>
          <div style={{ fontSize: "2rem", fontWeight: 800, color: "var(--navy-900)" }}>
            {pendingPrediction ? pendingPrediction.letter : "—"}
          </div>
          {pendingPrediction && (
            <div className="muted" style={{ fontSize: "0.84rem" }}>
              Confidence: {Math.round((pendingPrediction.confidence || 0) * 100)}%
              {pendingPrediction.routed_specialist
                ? ` • Refined by ${pendingPrediction.routed_specialist}`
                : ""}
              {isLowConf ? " — Low confidence (<55%); verify posture before confirming" : ""}
            </div>
          )}
        </div>

        <div className="control-row" style={{ marginTop: 0 }}>
          <button
            type="button"
            className={isLowConf ? "btn btn-secondary" : "btn btn-teal"}
            disabled={!pendingPrediction}
            onClick={() => onConfirmLetter(pendingPrediction?.prediction_id)}
          >
            {isLowConf ? "Confirm Anyway (Low Conf.)" : "Confirm Letter"}
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            disabled={!pendingPrediction}
            onClick={onRejectLetter}
          >
            Reject
          </button>
        </div>
      </div>

      <div style={{ marginTop: "0.9rem" }}>
        <div className="muted" style={{ fontSize: "0.85rem", marginBottom: "0.35rem" }}>
          Confirmed letters (supports repeated letters such as APPLE):
        </div>
        <div className="output-box" style={{ minHeight: "54px", fontSize: "1.15rem" }}>
          {confirmedLetters.length > 0 ? (
            <span>{confirmedLetters.join(" ")} <span className="muted">({currentWord})</span></span>
          ) : (
            <span className="muted" style={{ fontWeight: 400, fontSize: "0.95rem" }}>
              No letters confirmed yet. Hold an ISL alphabet sign and click Confirm Letter.
            </span>
          )}
        </div>
      </div>

      <div className="control-row">
        <button
          type="button"
          className="btn btn-secondary"
          disabled={confirmedLetters.length === 0}
          onClick={onBackspace}
        >
          Backspace
        </button>
        <button
          type="button"
          className="btn btn-secondary"
          disabled={confirmedLetters.length === 0}
          onClick={onClearWord}
        >
          Clear Word
        </button>
        <button
          type="button"
          className="btn btn-primary"
          disabled={confirmedLetters.length === 0}
          onClick={onCompleteWord}
        >
          Add Word
        </button>
        <button
          type="button"
          className="btn btn-secondary"
          disabled={confirmedLetters.length === 0}
          onClick={onInsertSpace}
        >
          Space / Commit Word
        </button>
      </div>
    </section>
  );
}
