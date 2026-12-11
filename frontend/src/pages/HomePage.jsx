import React from "react";
import { Link } from "react-router-dom";

export default function HomePage() {
  return (
    <div>
      <section className="hero">
        <span className="badge badge-ready" style={{ marginBottom: "0.9rem" }}>
          Accessibility Platform • Sir MVIT ISE 2026
        </span>
        <h1>Bridging Communication Through Indian Sign Language</h1>
        <p>
          Translate supported Indian Sign Language gestures into readable text using your camera.
          Communicate naturally with continuous sign recognition and adaptive fingerspelling assistance.
        </p>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem" }}>
          <Link to="/translator" className="btn btn-teal">
            Start Translating
          </Link>
          <Link to="/how-it-works" className="btn btn-secondary">
            Explore Architecture
          </Link>
          <Link to="/vocabulary" className="btn btn-secondary">
            Check Supported Vocabulary
          </Link>
        </div>
      </section>

      <section style={{ marginBottom: "1.75rem" }}>
        <h2 className="section-title">How It Works</h2>
        <div className="grid-3">
          <article className="card">
            <h3 style={{ marginTop: 0 }}>Continuous Sign Recognition</h3>
            <p className="muted">
              Uses MediaPipe Holistic (228 shoulder-normalised features per frame) and a PyTorch
              Bidirectional GRU with CTC decoding to recognise continuous ISL sequences up to 256 frames.
            </p>
          </article>
          <article className="card">
            <h3 style={{ marginTop: 0 }}>Adaptive Fingerspelling Fallback</h3>
            <p className="muted">
              Switch anytime to 128-D Hand Landmarker alphabet recognition powered by Random Forest and
              adaptive specialist classifiers, with explicit user confirmation before committing each letter.
            </p>
          </article>
          <article className="card">
            <h3 style={{ marginTop: 0 }}>Real-Time Translation &amp; Speech</h3>
            <p className="muted">
              Continuous glosses and fingerspelled words share a single message timeline, formatted by a
              lightweight local Python NLP layer with optional browser text-to-speech.
            </p>
          </article>
        </div>
      </section>

      <section className="grid-2">
        <article className="card">
          <h2 className="section-title">Privacy by Design</h2>
          <ul style={{ margin: 0, paddingLeft: "1.2rem" }}>
            <li>Video-only webcam capture — no microphone or audio access is requested.</li>
            <li>Frames are processed transiently in memory over WebSocket and never stored permanently.</li>
            <li>All recognition runs locally on the FastAPI backend without cloud AI APIs or user accounts.</li>
          </ul>
        </article>
        <article className="card">
          <h2 className="section-title">Vocabulary &amp; Scope</h2>
          <p className="muted" style={{ marginTop: 0 }}>
            Continuous recognition is constrained to signs present in the loaded ISL-CSLTR model weights.
            Unfamiliar words, names, and unsupported signs are handled cleanly via user-selected
            fingerspelling fallback (A–Z). Visit the <Link to="/vocabulary">Vocabulary</Link> page to
            inspect live model readiness.
          </p>
        </article>
      </section>
    </div>
  );
}
