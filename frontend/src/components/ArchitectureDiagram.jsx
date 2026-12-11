import React from "react";

export default function ArchitectureDiagram() {
  const boxStyle = {
    border: "1px solid var(--border-strong)",
    borderRadius: "10px",
    padding: "0.7rem 0.9rem",
    background: "#ffffff",
    textAlign: "center",
    fontSize: "0.88rem"
  };

  return (
    <div className="card" style={{ background: "#f8fafc" }} aria-label="Hybrid ISL System Architecture Diagram">
      <div style={{ ...boxStyle, background: "var(--navy-900)", color: "#ffffff", fontWeight: 700, marginBottom: "0.9rem" }}>
        React Webcam Capture (640×480 JPEG) → Binary WebSocket → FastAPI + OpenCV Decoding
      </div>
      <div className="grid-2">
        <div className="card" style={{ borderTop: "4px solid var(--blue-700)" }}>
          <h3 style={{ marginTop: 0, fontSize: "1rem", color: "var(--navy-900)" }}>
            Continuous Sign Recognition Pipeline
          </h3>
          <ol style={{ margin: 0, paddingLeft: "1.2rem", fontSize: "0.9rem" }}>
            <li>MediaPipe Holistic (Hands + Pose)</li>
            <li>228 features/frame + shoulder normalisation</li>
            <li>Bounded temporal buffer (up to 256 frames)</li>
            <li>PyTorch BiGRU + CTC greedy decoding</li>
            <li>Provisional → User-committed gloss sequence</li>
          </ol>
        </div>
        <div className="card" style={{ borderTop: "4px solid var(--teal-600)" }}>
          <h3 style={{ marginTop: 0, fontSize: "1rem", color: "var(--navy-900)" }}>
            Adaptive Fingerspelling Fallback Pipeline
          </h3>
          <ol style={{ margin: 0, paddingLeft: "1.2rem", fontSize: "0.9rem" }}>
            <li>MediaPipe Hand Landmarker (2 hands)</li>
            <li>128 features/frame + wrist/scale/depth normalisation</li>
            <li>Random Forest (300 trees) + 7 RF/SVM specialists</li>
            <li>Temporal probability averaging (every 3rd frame)</li>
            <li>User-confirmed letter → word assembly</li>
          </ol>
        </div>
      </div>
      <div style={{ ...boxStyle, background: "var(--teal-50)", borderColor: "var(--teal-600)", marginTop: "0.9rem", fontWeight: 600 }}>
        Unified Message Composition → Lightweight Python NLP → Readable Text &amp; Browser Speech Synthesis
      </div>
    </div>
  );
}
