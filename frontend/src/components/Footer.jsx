import React from "react";
import { Link } from "react-router-dom";

export default function Footer() {
  return (
    <footer className="footer">
      <div className="footer-inner">
        <div>
          <strong>ISL Translator</strong> — Continuous Sign Recognition with Adaptive Fingerspelling Fallback
        </div>
        <div>
          Sir M. Visvesvaraya Institute of Technology • Dept. of Information Science &amp; Engineering (2026)
        </div>
        <div>
          <Link to="/help">Privacy &amp; Setup Help</Link>
        </div>
      </div>
    </footer>
  );
}
