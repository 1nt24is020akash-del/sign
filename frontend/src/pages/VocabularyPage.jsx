import React, { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import StatusBadge from "../components/StatusBadge";
import { apiUrl, fetchVocabulary } from "../services/api";

export default function VocabularyPage() {
  const [vocab, setVocab] = useState(null);
  const [error, setError] = useState(null);
  const [search, setSearch] = useState("");
  const [activeSentence, setActiveSentence] = useState(null);
  const [activeLetter, setActiveLetter] = useState(null);

  useEffect(() => {
    fetchVocabulary()
      .then(setVocab)
      .catch((err) => setError(err.message));
  }, []);

  const filteredSentences = useMemo(() => {
    const sentences = vocab?.continuous?.sentences || [];
    const q = search.trim().toLowerCase();
    if (!q) return sentences;
    return sentences.filter(
      (s) =>
        s.sentence.toLowerCase().includes(q) ||
        (s.glosses || []).some((g) => g.toLowerCase().includes(q))
    );
  }, [vocab, search]);

  const filteredContinuous = useMemo(() => {
    const labels = vocab?.continuous?.labels || [];
    const q = search.trim().toLowerCase();
    return q ? labels.filter((l) => l.toLowerCase().includes(q)) : labels;
  }, [vocab, search]);

  const filteredAlphabet = useMemo(() => {
    const items = vocab?.fingerspelling?.alphabet_media || [];
    const fallback = (vocab?.fingerspelling?.labels || []).map((letter) => ({
      letter,
      image_available: false,
      image_url: null
    }));
    const list = items.length > 0 ? items : fallback;
    const q = search.trim().toLowerCase();
    return q ? list.filter((item) => item.letter.toLowerCase().includes(q)) : list;
  }, [vocab, search]);

  return (
    <div>
      <h1 className="section-title" style={{ fontSize: "1.75rem" }}>Supported Vocabulary &amp; Practice</h1>
      <p className="muted">
        Populated directly from loaded model metadata and verified dataset media. Watch a sign demonstration or open any item in Live Translator to practise.
      </p>

      <div className="card" style={{ marginBottom: "1.25rem" }}>
        <label htmlFor="vocab-search" className="sr-only">Search vocabulary</label>
        <input
          id="vocab-search"
          type="search"
          placeholder="Search supported sentences, glosses, or A–Z letters..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          style={{
            width: "100%",
            padding: "0.65rem 0.9rem",
            borderRadius: "8px",
            border: "1px solid var(--border-strong)",
            fontSize: "0.96rem"
          }}
        />
      </div>

      {error && (
        <div className="alert alert-error" style={{ marginBottom: "1rem" }}>
          Could not reach backend vocabulary API: {error}
        </div>
      )}

      {activeSentence && (
        <section className="card" style={{ marginBottom: "1.25rem", borderLeft: "4px solid var(--blue-700)" }} aria-label="Sentence demonstration video">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem" }}>
            <div>
              <h2 style={{ margin: 0, fontSize: "1.15rem" }}>Demo: &ldquo;{activeSentence.sentence}&rdquo;</h2>
              <p className="muted" style={{ margin: "0.2rem 0 0", fontSize: "0.9rem" }}>
                Gloss sequence: <strong>{(activeSentence.glosses || []).join(" ")}</strong>
              </p>
            </div>
            <div style={{ display: "flex", gap: "0.5rem" }}>
              <Link
                to={`/translator?mode=continuous&practice=${encodeURIComponent(activeSentence.id)}&glosses=${encodeURIComponent((activeSentence.glosses || []).join(" "))}`}
                className="btn btn-teal"
              >
                Practise in Live Translator
              </Link>
              <button type="button" className="btn btn-secondary" onClick={() => setActiveSentence(null)}>
                Close Demo
              </button>
            </div>
          </div>
          {activeSentence.video_available && (
            <div style={{ marginTop: "0.85rem", maxWidth: "460px" }}>
              <video
                key={activeSentence.video_url}
                src={apiUrl(activeSentence.video_url)}
                controls
                autoPlay
                loop
                muted
                playsInline
                style={{ width: "100%", borderRadius: "10px", background: "#0f172a" }}
              />
              <p className="muted" style={{ fontSize: "0.78rem", marginTop: "0.35rem", marginBottom: 0 }}>
                Source: {vocab?.continuous?.license}
              </p>
            </div>
          )}
        </section>
      )}

      {activeLetter && (
        <section className="card" style={{ marginBottom: "1.25rem", borderLeft: "4px solid var(--teal-600)" }} aria-label="Alphabet reference preview">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem" }}>
            <div style={{ display: "flex", alignItems: "center", gap: "1rem" }}>
              {activeLetter.image_available && (
                <img
                  src={apiUrl(activeLetter.image_url)}
                  alt={`ISL fingerspelling reference for letter ${activeLetter.letter}`}
                  style={{ width: "140px", height: "140px", objectFit: "cover", borderRadius: "10px", border: "1px solid var(--border-subtle)" }}
                />
              )}
              <div>
                <h2 style={{ margin: 0, fontSize: "1.2rem" }}>ISL Alphabet Reference: {activeLetter.letter}</h2>
                <p className="muted" style={{ margin: "0.25rem 0 0", fontSize: "0.88rem" }}>
                  Note: Many ISL letters use two hands (unlike one-handed ASL). Match this handshape in Fingerspelling mode.
                </p>
                <p className="muted" style={{ margin: "0.25rem 0 0", fontSize: "0.78rem" }}>
                  Source: {vocab?.fingerspelling?.license}
                </p>
              </div>
            </div>
            <div style={{ display: "flex", gap: "0.5rem" }}>
              <Link
                to={`/translator?mode=fingerspelling&letter=${encodeURIComponent(activeLetter.letter)}`}
                className="btn btn-teal"
              >
                Practise Letter {activeLetter.letter}
              </Link>
              <button type="button" className="btn btn-secondary" onClick={() => setActiveLetter(null)}>
                Close
              </button>
            </div>
          </div>
        </section>
      )}

      {vocab && (
        <div className="grid-2">
          <section className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.65rem" }}>
              <h2 className="section-title" style={{ margin: 0 }}>Continuous Glosses ({vocab.continuous.dataset})</h2>
              <StatusBadge label={vocab.continuous.status} status={vocab.continuous.status} />
            </div>
            <p className="muted" style={{ fontSize: "0.9rem" }}>
              Total loaded glosses: <strong>{vocab.continuous.total_glosses}</strong> • Supported sentences: <strong>{filteredSentences.length}</strong>
            </p>
            <p className="muted" style={{ fontSize: "0.85rem" }}>{vocab.continuous.note}</p>

            {filteredSentences.length > 0 && (
              <div style={{ maxHeight: "340px", overflowY: "auto", border: "1px solid var(--border-subtle)", borderRadius: "10px", padding: "0.6rem", marginBottom: "0.9rem" }}>
                {filteredSentences.map((item) => (
                  <div
                    key={item.id}
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: "0.6rem",
                      padding: "0.45rem 0.35rem",
                      borderBottom: "1px solid #eef2f7"
                    }}
                  >
                    <div>
                      <div style={{ fontWeight: 600, fontSize: "0.92rem" }}>{item.sentence}</div>
                      <div className="muted" style={{ fontSize: "0.8rem" }}>
                        Glosses: {(item.glosses || []).join(" ")}
                      </div>
                    </div>
                    <button
                      type="button"
                      className="btn btn-secondary"
                      style={{ padding: "0.3rem 0.65rem", fontSize: "0.82rem", whiteSpace: "nowrap" }}
                      onClick={() => setActiveSentence(item)}
                    >
                      Watch &amp; Practise
                    </button>
                  </div>
                ))}
              </div>
            )}

            {filteredContinuous.length > 0 ? (
              <div className="gloss-chip-row">
                {filteredContinuous.map((label) => (
                  <span key={label} className="gloss-chip">{label}</span>
                ))}
              </div>
            ) : vocab.continuous.available ? (
              <p className="muted" style={{ fontSize: "0.88rem" }}>
                No continuous glosses match &ldquo;{search}&rdquo;.
              </p>
            ) : (
              <div className="alert alert-warn">
                No continuous gloss vocabulary is currently loaded. Train or mount compatible BiGRU+CTC weights to populate this list.
              </div>
            )}
          </section>

          <section className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.65rem" }}>
              <h2 className="section-title" style={{ margin: 0 }}>Fingerspelling Alphabet ({vocab.fingerspelling.dataset})</h2>
              <StatusBadge label={vocab.fingerspelling.status} status={vocab.fingerspelling.status} />
            </div>
            <p className="muted" style={{ fontSize: "0.9rem" }}>
              Total loaded alphabet classes: <strong>{vocab.fingerspelling.total_classes}</strong> (A–Z)
            </p>
            <p className="muted" style={{ fontSize: "0.85rem" }}>{vocab.fingerspelling.note}</p>

            {filteredAlphabet.length > 0 ? (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(84px, 1fr))", gap: "0.6rem", marginTop: "0.75rem" }}>
                {filteredAlphabet.map((item) => (
                  <button
                    key={item.letter}
                    type="button"
                    onClick={() => setActiveLetter(item)}
                    className="card"
                    style={{
                      padding: "0.45rem",
                      textAlign: "center",
                      cursor: "pointer",
                      border: activeLetter?.letter === item.letter ? "2px solid var(--teal-600)" : "1px solid var(--border-subtle)"
                    }}
                    title={`View and practise ISL letter ${item.letter}`}
                  >
                    {item.image_available && (
                      <img
                        src={apiUrl(item.image_url)}
                        alt={`ISL letter ${item.letter}`}
                        loading="lazy"
                        style={{ width: "100%", height: "62px", objectFit: "cover", borderRadius: "6px", marginBottom: "0.3rem" }}
                      />
                    )}
                    <div style={{ fontWeight: 700, color: "var(--teal-700)" }}>{item.letter}</div>
                  </button>
                ))}
              </div>
            ) : vocab.fingerspelling.available ? (
              <p className="muted" style={{ fontSize: "0.88rem" }}>
                No alphabet letters match &ldquo;{search}&rdquo;.
              </p>
            ) : (
              <div className="alert alert-warn">
                No fingerspelling classifier weights are currently loaded. Train on RealSign ISL 128-D features to enable A–Z recognition.
              </div>
            )}

            <div style={{ marginTop: "1rem", fontSize: "0.86rem" }} className="muted">
              <strong>Configured Specialist Ambiguity Groups:</strong>{" "}
              {Object.entries(vocab.fingerspelling.specialist_groups || {})
                .map(([name, cls]) => `${name} (${cls.join("/")})`)
                .join(", ")}
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
