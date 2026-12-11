import React from "react";
import ArchitectureDiagram from "../components/ArchitectureDiagram";

const STEPS = [
  { title: "1. Camera Capture", desc: "Browser MediaDevices captures video-only frames (640×480) on a canvas without audio or permanent storage." },
  { title: "2. MediaPipe Landmark Extraction", desc: "Continuous mode extracts 228 shoulder-normalised Holistic features; fingerspelling extracts 128 wrist/scale/depth-normalised Hand features." },
  { title: "3. Temporal Sequence Formation", desc: "Continuous frames enter a bounded 256-frame sequence buffer because the BiGRU requires temporal context." },
  { title: "4. BiGRU Recognition", desc: "A PyTorch Bidirectional GRU processes the 228-D sequence and outputs framewise class log-probabilities." },
  { title: "5. CTC Decoding", desc: "Connectionist Temporal Classification greedy decoding removes blanks and collapses consecutive duplicates while keeping blank-separated repeats." },
  { title: "6. Adaptive Fingerspelling Fallback", desc: "User-selected mode runs a 300-tree Random Forest plus up to 7 RF/SVM specialists, averaging probabilities every 3rd frame for explicit letter confirmation." },
  { title: "7. Text Conversion", desc: "A lightweight local Python NLP module joins continuous glosses and confirmed words with conservative formatting." },
  { title: "8. Speech Output", desc: "The browser Speech Synthesis API reads committed text aloud on demand with selectable voice and rate." }
];

export default function HowItWorksPage() {
  return (
    <div>
      <h1 className="section-title" style={{ fontSize: "1.75rem" }}>How It Works</h1>
      <p className="muted">
        End-to-end hybrid architecture combining continuous temporal sequence recognition with user-confirmed fingerspelling fallback.
      </p>

      <ArchitectureDiagram />

      <div className="grid-2" style={{ marginTop: "1.25rem" }}>
        {STEPS.map((s) => (
          <article key={s.title} className="card">
            <h2 style={{ marginTop: 0, fontSize: "1.05rem", color: "var(--navy-900)" }}>{s.title}</h2>
            <p className="muted" style={{ marginBottom: 0 }}>{s.desc}</p>
          </article>
        ))}
      </div>

      <section className="card" style={{ marginTop: "1.25rem" }}>
        <h2 className="section-title">Continuous Signs vs. Alphabet Fingerspelling vs. Natural-Language Translation</h2>
        <ul style={{ margin: 0, paddingLeft: "1.2rem" }}>
          <li><strong>Continuous Sign Recognition:</strong> Recognises multi-frame dynamic sign sequences (glosses) from upper-body and dual-hand trajectories.</li>
          <li><strong>Isolated Alphabet Recognition (Fingerspelling):</strong> Recognises static/near-static letter handshapes for out-of-vocabulary names and technical terms, confirmed letter by letter by the user.</li>
          <li><strong>Natural-Language Translation:</strong> Formats confirmed gloss sequences into readable English text conservatively without inventing unverified facts.</li>
        </ul>
      </section>
    </div>
  );
}
