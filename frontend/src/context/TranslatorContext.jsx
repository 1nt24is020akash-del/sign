import React, { createContext, useCallback, useContext, useState } from "react";
import { fetchModelsStatus, requestTranslation } from "../services/api";

const TranslatorContext = createContext(null);

export function TranslatorProvider({ children }) {
  const [mode, setMode] = useState("continuous"); // continuous | fingerspelling
  const [recognitionStatus, setRecognitionStatus] = useState("stopped");
  const [modelsStatus, setModelsStatus] = useState(null);
  const [provisionalGlosses, setProvisionalGlosses] = useState([]);
  const [committedTokens, setCommittedTokens] = useState([]);
  const [confirmedLetters, setConfirmedLetters] = useState([]);
  const [pendingPrediction, setPendingPrediction] = useState(null);
  const [translatedText, setTranslatedText] = useState("");
  const [landmarks, setLandmarks] = useState({});
  const [warning, setWarning] = useState(null);
  const [confidence, setConfidence] = useState(null);
  const [detectedHands, setDetectedHands] = useState(0);
  const [handPresence, setHandPresence] = useState({
    left_hand: false,
    right_hand: false,
    pose: false
  });
  const [telemetry, setTelemetry] = useState({
    frames_received: 0,
    frames_processed: 0,
    frames_dropped: 0,
    buffer_frames: 0,
    latency_ms: null,
    transmitted_fps: 0
  });

  const refreshModelsStatus = useCallback(async () => {
    try {
      const data = await fetchModelsStatus();
      setModelsStatus(data);
      return data;
    } catch {
      return null;
    }
  }, []);

  const syncTranslationLocally = useCallback(async (tokens) => {
    const glosses = tokens.map((t) => t.value);
    if (glosses.length === 0) {
      setTranslatedText("");
      return;
    }
    try {
      const res = await requestTranslation(glosses);
      setTranslatedText(res.translated_text);
    } catch {
      setTranslatedText(glosses.join(" "));
    }
  }, []);

  const handleServerMessage = useCallback((msg) => {
    if (msg.type === "session_ready" || msg.type === "state_update") {
      if (msg.type === "state_update" && msg.mode) setMode(msg.mode);
      if (Array.isArray(msg.provisional_glosses)) setProvisionalGlosses(msg.provisional_glosses);
      if (Array.isArray(msg.committed_tokens)) setCommittedTokens(msg.committed_tokens);
      if (Array.isArray(msg.confirmed_letters)) setConfirmedLetters(msg.confirmed_letters);
      if (typeof msg.translated_text === "string") setTranslatedText(msg.translated_text);
      if (msg.pending_prediction !== undefined) setPendingPrediction(msg.pending_prediction);
      if (msg.models) setModelsStatus(msg.models);
      if (msg.telemetry) {
        setTelemetry((prev) => ({ ...prev, ...msg.telemetry }));
      }
      if (msg.active === false && msg.type === "state_update" && msg.event === "stop") {
        setRecognitionStatus("stopped");
        setLandmarks({});
        setDetectedHands(0);
      }
      return;
    }

    if (msg.type === "recognition_update") {
      setRecognitionStatus(msg.status || "recognising");
      setWarning(msg.warning || null);
      setConfidence(msg.confidence ?? null);
      if (Array.isArray(msg.provisional_glosses)) setProvisionalGlosses(msg.provisional_glosses);
      if (Array.isArray(msg.committed_tokens)) setCommittedTokens(msg.committed_tokens);
      if (typeof msg.translated_text === "string") setTranslatedText(msg.translated_text);
      if (msg.landmarks !== undefined) setLandmarks(msg.landmarks || {});
      if (typeof msg.detected_hands === "number") setDetectedHands(msg.detected_hands);
      if (msg.presence) setHandPresence((prev) => ({ ...prev, ...msg.presence }));
      setTelemetry((prev) => ({
        ...prev,
        ...(msg.telemetry || {}),
        latency_ms: msg.latency_ms || prev.latency_ms
      }));
      return;
    }

    if (msg.type === "letter_prediction") {
      setRecognitionStatus(msg.status || "sampling");
      setWarning(msg.warning || null);
      if (msg.landmarks !== undefined) setLandmarks(msg.landmarks || {});
      if (typeof msg.detected_hands === "number") setDetectedHands(msg.detected_hands);
      if (msg.presence) setHandPresence((prev) => ({ ...prev, ...msg.presence }));
      if (msg.letter && msg.prediction_id) {
        setPendingPrediction({
          prediction_id: msg.prediction_id,
          letter: msg.letter,
          confidence: msg.confidence,
          is_low_confidence: msg.is_low_confidence,
          routed_specialist: msg.routed_specialist,
          top_candidates: msg.top_candidates || []
        });
      }
      setTelemetry((prev) => ({
        ...prev,
        ...(msg.telemetry || {}),
        latency_ms: msg.latency_ms || prev.latency_ms
      }));
      return;
    }

    if (msg.type === "error") {
      setWarning(msg.message || "Backend processing error.");
    }
  }, []);

  const localConfirmLetter = useCallback((letter) => {
    if (!letter) return;
    setConfirmedLetters((prev) => [...prev, letter]);
    setPendingPrediction(null);
  }, []);

  const localBackspace = useCallback(() => {
    setConfirmedLetters((prev) => prev.slice(0, -1));
  }, []);

  const localClearWord = useCallback(() => {
    setConfirmedLetters([]);
    setPendingPrediction(null);
  }, []);

  const localCompleteWord = useCallback(() => {
    setConfirmedLetters((prev) => {
      if (prev.length === 0) return prev;
      const word = prev.join("");
      setCommittedTokens((tokens) => {
        const next = [
          ...tokens,
          { value: word, source: "fingerspelling", confirmed: true, timestamp: Date.now() / 1000 }
        ];
        syncTranslationLocally(next);
        return next;
      });
      return [];
    });
    setPendingPrediction(null);
  }, [syncTranslationLocally]);

  const localUndo = useCallback(() => {
    setCommittedTokens((prev) => {
      const next = prev.slice(0, -1);
      syncTranslationLocally(next);
      return next;
    });
  }, [syncTranslationLocally]);

  const localClearMessage = useCallback(() => {
    setCommittedTokens([]);
    setProvisionalGlosses([]);
    setConfirmedLetters([]);
    setPendingPrediction(null);
    setTranslatedText("");
    setWarning(null);
  }, []);

  const value = {
    mode,
    setMode,
    recognitionStatus,
    setRecognitionStatus,
    modelsStatus,
    refreshModelsStatus,
    provisionalGlosses,
    committedTokens,
    confirmedLetters,
    pendingPrediction,
    setPendingPrediction,
    translatedText,
    landmarks,
    warning,
    setWarning,
    confidence,
    detectedHands,
    handPresence,
    telemetry,
    setTelemetry,
    handleServerMessage,
    localConfirmLetter,
    localBackspace,
    localClearWord,
    localCompleteWord,
    localUndo,
    localClearMessage
  };

  return (
    <TranslatorContext.Provider value={value}>
      {children}
    </TranslatorContext.Provider>
  );
}

export function useTranslator() {
  const ctx = useContext(TranslatorContext);
  if (!ctx) throw new Error("useTranslator must be used within TranslatorProvider");
  return ctx;
}
