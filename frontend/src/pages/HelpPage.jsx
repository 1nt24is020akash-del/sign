import React from "react";

export default function HelpPage() {
  return (
    <div>
      <h1 className="section-title" style={{ fontSize: "1.75rem" }}>Instructions &amp; Troubleshooting</h1>

      <div className="grid-2">
        <section className="card">
          <h2 className="section-title">Camera &amp; Framing Guide</h2>
          <ul>
            <li><strong>Permissions:</strong> Click <em>Enable Camera</em> and allow video access when prompted. Audio is never requested.</li>
            <li><strong>Lighting:</strong> Use even front lighting; avoid bright windows or lamps directly behind you.</li>
            <li><strong>Positioning:</strong> Sit ~0.6–1.2 m from the webcam so both shoulders and both hands fit comfortably in frame.</li>
            <li><strong>Both Hands Visible:</strong> Keep hands unoccluded against a calm background for reliable Holistic &amp; Hand Landmarker tracking.</li>
          </ul>
        </section>

        <section className="card">
          <h2 className="section-title">Using Continuous &amp; Fingerspelling Modes</h2>
          <ul>
            <li><strong>Continuous Mode:</strong> Click <em>Start</em>, sign naturally, review provisional glosses, then click <em>Complete Sentence</em> to commit and format.</li>
            <li><strong>Fingerspelling Mode:</strong> Switch to <em>Fingerspelling</em> for names or unsupported words. Hold a letter sign until a prediction appears.</li>
            <li><strong>Confirm Letters:</strong> Click <em>Confirm Letter</em> to append (repeated letters like <code>APPLE</code> are preserved), or <em>Reject</em> to retry.</li>
            <li><strong>Finish Word:</strong> Use <em>Backspace</em>, <em>Clear Word</em>, and <em>Add Word</em> to insert the spelled word into the shared message.</li>
          </ul>
        </section>

        <section className="card">
          <h2 className="section-title">Connection &amp; Model Troubleshooting</h2>
          <ul>
            <li><strong>Backend Disconnected:</strong> Verify Uvicorn is running on port <code>8000</code> and WebSocket origin matches <code>WS_ALLOWED_ORIGINS</code>.</li>
            <li><strong>Model Unavailable:</strong> If weights are missing, landmark extraction still runs, while recognition displays an explicit unavailable warning instead of fake predictions.</li>
            <li><strong>Correcting Messages:</strong> Use <em>Undo</em> to remove the last committed token or <em>Clear</em> to reset the message.</li>
          </ul>
        </section>

        <section className="card">
          <h2 className="section-title">Privacy &amp; FAQ</h2>
          <ul>
            <li><strong>Are videos saved?</strong> No. Raw camera frames exist only in memory during active recognition and are discarded immediately.</li>
            <li><strong>Does this work offline?</strong> Yes. All CV, ML inference, and lightweight NLP run locally; speech uses your browser&apos;s built-in Speech Synthesis API.</li>
            <li><strong>Why must letters be confirmed?</strong> Explicit confirmation prevents accidental spurious frames from corrupting spelled names or words.</li>
          </ul>
        </section>
      </div>
    </div>
  );
}
