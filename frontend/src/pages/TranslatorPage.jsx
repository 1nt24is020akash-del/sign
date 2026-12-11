import React, { useCallback, useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import FingerspellingControls from "../components/FingerspellingControls";
import FullscreenDisplay from "../components/FullscreenDisplay";
import StatusBadge from "../components/StatusBadge";
import TranslationPanel from "../components/TranslationPanel";
import WebcamPanel from "../components/WebcamPanel";
import { useTranslator } from "../context/TranslatorContext";
import { useRecognitionSocket } from "../hooks/useRecognitionSocket";
import { useSpeechSynthesis } from "../hooks/useSpeechSynthesis";
import { useWebcam } from "../hooks/useWebcam";
import { apiUrl } from "../services/api";

export default function TranslatorPage() {
  const {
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
  } = useTranslator();

  const {
    videoRef,
    videoDimensions,
    cameraState,
    cameraError,
    enableCamera,
    stopCamera,
    captureJpegBytes
  } = useWebcam();

  const speech = useSpeechSynthesis();

  const {
    connectionState,
    socketError,
    connect,
    disconnect,
    sendControl,
    sendFrame
  } = useRecognitionSocket(handleServerMessage);

  const [searchParams, setSearchParams] = useSearchParams();
  const [isRunning, setIsRunning] = useState(false);
  const [showLandmarks, setShowLandmarks] = useState(true);
  const [targetFps, setTargetFps] = useState(
    Number(import.meta.env.VITE_TARGET_FPS || 15)
  );
  const [fullscreenOpen, setFullscreenOpen] = useState(false);
  const [pendingLowConfCommit, setPendingLowConfCommit] = useState(false);
  const [practiceLetter, setPracticeLetter] = useState(searchParams.get("letter") || "A");
  const practiceSentenceId = searchParams.get("practice");
  const practiceGlosses = searchParams.get("glosses");

  useEffect(() => {
    const paramMode = searchParams.get("mode");
    if (paramMode === "continuous" || paramMode === "fingerspelling") {
      setMode(paramMode);
    }
    const letterParam = searchParams.get("letter");
    if (letterParam) setPracticeLetter(letterParam.toUpperCase());
  }, [searchParams, setMode]);

  const captureBusyRef = useRef(false);
  const sentTimestampsRef = useRef([]);

  useEffect(() => {
    refreshModelsStatus();
    connect();
    return () => {
      disconnect();
    };
  }, [refreshModelsStatus, connect, disconnect]);

  // Keep backend session mode & active recognition state synced across connects/reconnects
  useEffect(() => {
    if (connectionState !== "connected") return;
    if (isRunning) {
      sendControl({ type: "start", mode });
    } else {
      sendControl({ type: "set_mode", mode });
    }
  }, [connectionState, isRunning, mode, sendControl]);

  useEffect(() => {
    if (!isRunning || cameraState !== "ready" || connectionState !== "connected") {
      return undefined;
    }

    const intervalMs = Math.max(33, Math.round(1000 / targetFps));
    const timer = window.setInterval(async () => {
      if (captureBusyRef.current) return;
      captureBusyRef.current = true;
      try {
        const bytes = await captureJpegBytes(0.75);
        if (bytes) {
          const sent = sendFrame(bytes);
          if (sent) {
            const now = performance.now();
            sentTimestampsRef.current = [
              ...sentTimestampsRef.current.filter((t) => now - t <= 1000),
              now
            ];
            setTelemetry((prev) => ({
              ...prev,
              transmitted_fps: sentTimestampsRef.current.length
            }));
          }
        }
      } finally {
        captureBusyRef.current = false;
      }
    }, intervalMs);

    return () => {
      window.clearInterval(timer);
    };
  }, [isRunning, cameraState, connectionState, targetFps, captureJpegBytes, sendFrame, setTelemetry]);

  const handleModeSwitch = useCallback(
    (nextMode) => {
      setMode(nextMode);
      setWarning(null);
      sendControl({ type: "set_mode", mode: nextMode });
    },
    [setMode, setWarning, sendControl]
  );

  const handleStart = useCallback(async () => {
    setWarning(null);
    if (cameraState !== "ready") {
      const ok = await enableCamera();
      if (!ok) return;
    }
    if (connectionState !== "connected") {
      connect();
    }
    sendControl({ type: "start", mode });
    setIsRunning(true);
    setRecognitionStatus(mode === "continuous" ? "buffering" : "sampling");
  }, [
    cameraState,
    enableCamera,
    connectionState,
    connect,
    sendControl,
    mode,
    setRecognitionStatus,
    setWarning
  ]);

  const handleStop = useCallback(() => {
    setIsRunning(false);
    sendControl({ type: "stop" });
    stopCamera();
    setRecognitionStatus("stopped");
    setTelemetry((prev) => ({ ...prev, transmitted_fps: 0 }));
  }, [sendControl, stopCamera, setRecognitionStatus, setTelemetry]);

  const handleCompleteSentence = useCallback(() => {
    if (confidence !== null && confidence < 0.45 && !pendingLowConfCommit) {
      setPendingLowConfCommit(true);
      return;
    }
    setPendingLowConfCommit(false);
    sendControl({ type: "complete_sentence" });
  }, [sendControl, confidence, pendingLowConfCommit]);

  const handleDiscardProvisional = useCallback(() => {
    setPendingLowConfCommit(false);
    sendControl({ type: "set_mode", mode });
  }, [sendControl, mode]);

  const handleConfirmLetter = useCallback(
    (predictionId) => {
      if (!sendControl({ type: "confirm_letter", prediction_id: predictionId })) {
        localConfirmLetter(pendingPrediction?.letter);
      }
    },
    [sendControl, localConfirmLetter, pendingPrediction]
  );

  const handleRejectLetter = useCallback(() => {
    if (!sendControl({ type: "reject_letter" })) {
      localClearWord();
    }
  }, [sendControl, localClearWord]);

  const handleBackspace = useCallback(() => {
    if (!sendControl({ type: "backspace" })) localBackspace();
  }, [sendControl, localBackspace]);

  const handleClearWord = useCallback(() => {
    if (!sendControl({ type: "clear_word" })) localClearWord();
  }, [sendControl, localClearWord]);

  const handleCompleteWord = useCallback(() => {
    if (!sendControl({ type: "complete_word" })) localCompleteWord();
  }, [sendControl, localCompleteWord]);

  const handleInsertSpace = useCallback(() => {
    if (!sendControl({ type: "insert_space" })) localCompleteWord();
  }, [sendControl, localCompleteWord]);

  const handleUndo = useCallback(() => {
    if (!sendControl({ type: "undo" })) localUndo();
  }, [sendControl, localUndo]);

  const handleClear = useCallback(() => {
    speech.stop();
    if (!sendControl({ type: "clear_message" })) localClearMessage();
  }, [sendControl, localClearMessage, speech]);

  const handleCopy = useCallback(async () => {
    if (!translatedText || !navigator.clipboard) return false;
    await navigator.clipboard.writeText(translatedText);
    return true;
  }, [translatedText]);

  const activeModelStatus =
    mode === "continuous"
      ? modelsStatus?.continuous_model
      : modelsStatus?.fingerspelling_primary;

  return (
    <div>
      <div className="translator-header">
        <div>
          <h1 style={{ margin: 0, fontSize: "1.65rem" }}>Live Translator</h1>
          <p className="muted" style={{ margin: "0.2rem 0 0" }}>
            Select Continuous Sign Recognition or Adaptive Fingerspelling Fallback without losing your message.
          </p>
        </div>
        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <StatusBadge
            label={`Backend: ${connectionState}`}
            status={connectionState}
          />
          <StatusBadge
            label={`Camera: ${cameraState}`}
            status={cameraState === "ready" ? "ready" : cameraState}
          />
          <StatusBadge
            label={`Recognition: ${recognitionStatus}`}
            status={recognitionStatus}
          />
        </div>
      </div>

      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem", marginBottom: "1rem" }}>
        <div className="mode-tabs" role="tablist" aria-label="Recognition mode">
          <button
            type="button"
            role="tab"
            aria-selected={mode === "continuous"}
            className={`mode-tab${mode === "continuous" ? " active" : ""}`}
            onClick={() => handleModeSwitch("continuous")}
          >
            Continuous Recognition
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "fingerspelling"}
            className={`mode-tab${mode === "fingerspelling" ? " active" : ""}`}
            onClick={() => handleModeSwitch("fingerspelling")}
          >
            Fingerspelling
          </button>
        </div>

        <label style={{ display: "inline-flex", alignItems: "center", gap: "0.45rem", fontSize: "0.88rem" }}>
          <span>Capture FPS:</span>
          <select
            value={targetFps}
            onChange={(e) => setTargetFps(Number(e.target.value))}
            style={{ padding: "0.3rem 0.5rem", borderRadius: "6px", border: "1px solid var(--border-strong)" }}
          >
            <option value={5}>5 FPS (Low CPU)</option>
            <option value={10}>10 FPS</option>
            <option value={15}>15 FPS (Balanced)</option>
            <option value={30}>30 FPS (Max)</option>
          </select>
        </label>
      </div>

      {socketError && (
        <div className="alert alert-error" style={{ marginBottom: "1rem" }} role="alert">
          <strong>Connection Issue:</strong> {socketError}{" "}
          <button type="button" className="btn btn-secondary" style={{ marginLeft: "0.5rem", padding: "0.25rem 0.65rem" }} onClick={connect}>
            Reconnect
          </button>
        </div>
      )}

      {activeModelStatus && activeModelStatus.status !== "ready" && (
        <div className="alert alert-warn" style={{ marginBottom: "1rem" }} role="status">
          <strong>Model Availability ({mode}):</strong> {activeModelStatus.detail}
        </div>
      )}

      {mode === "fingerspelling" &&
        modelsStatus?.fingerspelling_specialists &&
        modelsStatus.fingerspelling_specialists.status !== "ready" && (
          <div className="alert alert-info" style={{ marginBottom: "1rem" }}>
            <strong>Specialist Routing ({modelsStatus.fingerspelling_specialists.status}):</strong>{" "}
            {modelsStatus.fingerspelling_specialists.detail}
          </div>
        )}

      {warning && (
        <div className="alert alert-warn" style={{ marginBottom: "1rem" }} role="status">
          {warning}
        </div>
      )}

      {practiceSentenceId && mode === "continuous" && (
        <section className="card" style={{ marginBottom: "1rem", borderLeft: "4px solid var(--blue-700)" }} aria-label="Continuous practice prompt">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem" }}>
            <div style={{ display: "flex", alignItems: "center", gap: "0.85rem", flexWrap: "wrap" }}>
              <video
                src={apiUrl(`/api/media/sentence?id=${encodeURIComponent(practiceSentenceId)}`)}
                controls
                loop
                muted
                playsInline
                onError={(e) => {
                  e.currentTarget.style.display = "none";
                }}
                style={{ width: "180px", borderRadius: "8px", background: "#0f172a" }}
              />
              <div>
                <div style={{ fontWeight: 700 }}>Practice Target: &ldquo;{practiceSentenceId}&rdquo;</div>
                {practiceGlosses && (
                  <div className="muted" style={{ fontSize: "0.86rem" }}>Target glosses: {practiceGlosses}</div>
                )}
              </div>
            </div>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => setSearchParams({})}
            >
              Clear Practice Prompt
            </button>
          </div>
        </section>
      )}

      <div className="translator-panels">
        <div>
          <WebcamPanel
            videoRef={videoRef}
            videoDimensions={videoDimensions}
            cameraState={cameraState}
            cameraError={cameraError}
            landmarks={landmarks}
            showLandmarks={showLandmarks}
            onToggleLandmarks={setShowLandmarks}
            onRetryCamera={enableCamera}
          />

          <div className="control-row">
            <button
              type="button"
              className="btn btn-secondary"
              disabled={cameraState === "ready"}
              onClick={enableCamera}
            >
              Enable Camera
            </button>
            <button
              type="button"
              className="btn btn-teal"
              disabled={isRunning}
              onClick={handleStart}
            >
              Start
            </button>
            <button
              type="button"
              className="btn btn-danger"
              disabled={!isRunning && cameraState !== "ready"}
              onClick={handleStop}
            >
              Stop
            </button>
            {mode === "continuous" && (
              <button
                type="button"
                className={confidence !== null && confidence < 0.45 ? "btn btn-secondary" : "btn btn-primary"}
                disabled={provisionalGlosses.length === 0}
                onClick={handleCompleteSentence}
              >
                {pendingLowConfCommit
                  ? "Confirm Commit (Low Confidence)"
                  : confidence !== null && confidence < 0.45 && provisionalGlosses.length > 0
                    ? "Complete Sentence (Low Conf.)"
                    : "Complete Sentence"}
              </button>
            )}
            {pendingLowConfCommit && (
              <button
                type="button"
                className="btn btn-secondary"
                onClick={handleDiscardProvisional}
              >
                Discard Provisional
              </button>
            )}
          </div>
        </div>

        <div>
          <TranslationPanel
            translatedText={translatedText}
            committedTokens={committedTokens}
            provisionalGlosses={provisionalGlosses}
            confidence={confidence}
            speech={speech}
            onCopy={handleCopy}
            onClear={handleClear}
            onUndo={handleUndo}
            onOpenFullscreen={() => setFullscreenOpen(true)}
          />

          {mode === "fingerspelling" && (
            <FingerspellingControls
              pendingPrediction={pendingPrediction}
              confirmedLetters={confirmedLetters}
              practiceLetter={practiceLetter}
              onSelectPracticeLetter={setPracticeLetter}
              onConfirmLetter={handleConfirmLetter}
              onRejectLetter={handleRejectLetter}
              onBackspace={handleBackspace}
              onClearWord={handleClearWord}
              onCompleteWord={handleCompleteWord}
              onInsertSpace={handleInsertSpace}
            />
          )}
        </div>
      </div>

      <div className="card status-strip" style={{ marginTop: "1.25rem" }}>
        <span><strong>Tx FPS:</strong> {telemetry.transmitted_fps || 0}</span>
        <span><strong>Received:</strong> {telemetry.frames_received || 0}</span>
        <span><strong>Processed:</strong> {telemetry.frames_processed || 0}</span>
        <span><strong>Dropped:</strong> {telemetry.frames_dropped || 0}</span>
        <span>
          <strong>Detected Hands:</strong> {detectedHands}{" "}
          ({handPresence.left_hand ? "L" : "-"} / {handPresence.right_hand ? "R" : "-"})
        </span>
        <span>
          <strong>Model Status:</strong>{" "}
          {activeModelStatus ? activeModelStatus.status : "checking"}
          {mode === "fingerspelling" && modelsStatus?.fingerspelling_specialists
            ? ` (Specialists: ${modelsStatus.fingerspelling_specialists.loaded_count || 0}/${modelsStatus.fingerspelling_specialists.expected_count || 7})`
            : ""}
        </span>
        <span>
          <strong>Latest Prediction:</strong>{" "}
          {mode === "fingerspelling"
            ? (pendingPrediction
                ? `${pendingPrediction.letter} (${Math.round((pendingPrediction.confidence || 0) * 100)}%)`
                : "none")
            : (provisionalGlosses.length > 0 ? provisionalGlosses.join(" ") : "none")}
        </span>
        <span><strong>Seq Buffer:</strong> {telemetry.buffer_frames || 0} / 256</span>
        {telemetry.latency_ms && (
          <span>
            <strong>Latency (ms):</strong> decode {telemetry.latency_ms.decode} • CV {telemetry.latency_ms.extract} • model {telemetry.latency_ms.inference}
          </span>
        )}
      </div>

      {fullscreenOpen && (
        <FullscreenDisplay
          text={translatedText}
          onClose={() => setFullscreenOpen(false)}
        />
      )}
    </div>
  );
}
