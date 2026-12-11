import React from "react";

export default function StatusBadge({ label, status = "neutral" }) {
  const normalized = String(status || "neutral").toLowerCase();
  let variant = "neutral";
  if (["ready", "connected", "recognising", "awaiting_confirmation"].includes(normalized)) {
    variant = "ready";
  } else if (["degraded", "connecting", "requesting", "sampling", "buffering", "low_confidence", "no_hands_detected", "unknown_sign"].includes(normalized)) {
    variant = "degraded";
  } else if (["unavailable", "error", "denied", "model_unavailable", "extractor_unavailable"].includes(normalized)) {
    variant = "error";
  }

  return (
    <span className={`badge badge-${variant}`} role="status">
      {label}
    </span>
  );
}
