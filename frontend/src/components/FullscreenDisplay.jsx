import React from "react";

export default function FullscreenDisplay({ text, onClose }) {
  return (
    <div className="fullscreen-modal" role="dialog" aria-modal="true" aria-label="Full screen communication display">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <span style={{ fontWeight: 700, color: "#99f6e4" }}>ISL Translator — Partner View</span>
        <button type="button" className="btn btn-secondary" onClick={onClose}>
          Close Full Screen
        </button>
      </div>
      <div className="fullscreen-text">
        {text || "No committed message yet."}
      </div>
      <div style={{ textAlign: "center", color: "#94a3b8", fontSize: "0.9rem" }}>
        High-contrast communication view for face-to-face conversation
      </div>
    </div>
  );
}
