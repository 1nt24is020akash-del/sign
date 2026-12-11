import React from "react";

export default function AboutPage() {
  return (
    <div>
      <h1 className="section-title" style={{ fontSize: "1.75rem" }}>About the Project</h1>

      <section className="card" style={{ marginBottom: "1.25rem" }}>
        <h2 className="section-title">Real-Time Indian Sign Language Translator</h2>
        <p>
          <strong>Subtitle:</strong> Continuous Sign Recognition with Adaptive Fingerspelling Fallback
        </p>
        <p className="muted">
          Developed as a 5th Semester Mini Project (2026) at the{" "}
          <strong>Department of Information Science and Engineering, Sir M. Visvesvaraya Institute of Technology</strong>.
        </p>
      </section>

      <div className="grid-2">
        <section className="card">
          <h2 className="section-title">Project Objectives</h2>
          <ul>
            <li>Capture Indian Sign Language using a standard webcam without wearable sensors.</li>
            <li>Recognise continuous sign sequences using 228-D MediaPipe Holistic features and BiGRU + CTC.</li>
            <li>Support unfamiliar words and names through 128-D Hand Landmarker + Random Forest/SVM fingerspelling with user confirmation.</li>
            <li>Convert recognised glosses and spelled words into readable text and optional browser speech output.</li>
          </ul>
        </section>

        <section className="card">
          <h2 className="section-title">Approved Technology Stack</h2>
          <ul>
            <li><strong>Frontend:</strong> React.js, Vite, HTML5 Canvas, MediaDevices API, WebSocket API, Speech Synthesis API.</li>
            <li><strong>Backend:</strong> Python, FastAPI, Uvicorn, WebSockets, OpenCV, NumPy.</li>
            <li><strong>Vision &amp; ML:</strong> MediaPipe Holistic &amp; Hand Landmarker, PyTorch BiGRU+CTC, Scikit-learn Random Forest &amp; SVM, Joblib.</li>
          </ul>
        </section>

        <section className="card">
          <h2 className="section-title">Known Limitations</h2>
          <ul>
            <li>Continuous recognition vocabulary is bounded by the loaded ISL-CSLTR dataset weights.</li>
            <li>Fingerspelling recognises isolated letters, requires manual confirmation, and is sensitive to hand orientation and occlusion.</li>
            <li>Independent unseen-signer validation requires full local dataset access and evaluation runs.</li>
          </ul>
        </section>

        <section className="card">
          <h2 className="section-title">Future Scope</h2>
          <ul>
            <li>Expanding continuous ISL vocabulary across broader signers and lighting conditions.</li>
            <li>Signer-independent benchmark validation across held-out subjects.</li>
            <li>Optional contextual translation adapters (e.g., Amazon Bedrock) behind the modular translation interface.</li>
          </ul>
        </section>
      </div>
    </div>
  );
}
