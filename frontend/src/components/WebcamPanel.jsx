import React, { useEffect, useRef } from "react";

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17]
];

export default function WebcamPanel({
  videoRef,
  videoDimensions,
  cameraState,
  cameraError,
  landmarks,
  showLandmarks,
  onToggleLandmarks,
  onRetryCamera
}) {
  const overlayRef = useRef(null);

  useEffect(() => {
    const canvas = overlayRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const cw = canvas.width;
    const ch = canvas.height;
    ctx.clearRect(0, 0, cw, ch);
    if (!showLandmarks || !landmarks) return;

    const vw = videoDimensions?.width || cw;
    const vh = videoDimensions?.height || ch;
    const scale = Math.min(cw / vw, ch / vh);
    const drawW = vw * scale;
    const drawH = vh * scale;
    const offsetX = (cw - drawW) / 2;
    const offsetY = (ch - drawH) / 2;

    const toCanvasXY = ([x, y]) => [offsetX + x * drawW, offsetY + y * drawH];

    const drawHand = (pts, strokeColor, pointColor) => {
      if (!Array.isArray(pts) || pts.length === 0) return;
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 2;
      for (const [a, b] of HAND_CONNECTIONS) {
        if (pts[a] && pts[b]) {
          const [x1, y1] = toCanvasXY(pts[a]);
          const [x2, y2] = toCanvasXY(pts[b]);
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        }
      }
      ctx.fillStyle = pointColor;
      for (const pt of pts) {
        const [px, py] = toCanvasXY(pt);
        ctx.beginPath();
        ctx.arc(px, py, 3.6, 0, Math.PI * 2);
        ctx.fill();
      }
    };

    const drawPose = (pts) => {
      if (!Array.isArray(pts)) return;
      ctx.fillStyle = "#38bdf8";
      for (const pt of pts) {
        const [px, py] = toCanvasXY(pt);
        ctx.beginPath();
        ctx.arc(px, py, 3.0, 0, Math.PI * 2);
        ctx.fill();
      }
    };

    drawPose(landmarks.pose);
    drawHand(landmarks.left_hand, "rgba(20, 184, 166, 0.85)", "#2dd4bf");
    drawHand(landmarks.right_hand, "rgba(245, 158, 11, 0.85)", "#fbbf24");
  }, [landmarks, showLandmarks, videoDimensions]);

  return (
    <section className="card" aria-label="Live camera preview">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.75rem" }}>
        <h2 className="section-title" style={{ margin: 0 }}>Live Camera</h2>
        <label style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem", fontSize: "0.87rem", cursor: "pointer" }}>
          <input
            type="checkbox"
            checked={showLandmarks}
            onChange={(e) => onToggleLandmarks(e.target.checked)}
          />
          Show landmarks
        </label>
      </div>

      <div className="camera-stage">
        <video
          ref={videoRef}
          className="camera-video"
          autoPlay
          playsInline
          muted
          style={{ opacity: cameraState === "ready" ? 1 : 0 }}
        />
        <canvas
          ref={overlayRef}
          width={640}
          height={480}
          className="landmark-overlay"
          style={{ display: cameraState === "ready" && showLandmarks ? "block" : "none" }}
        />

        {cameraState !== "ready" && (
          <div className="camera-placeholder">
            {cameraState === "inactive" && (
              <p>Camera is inactive. Click <strong>Enable Camera</strong> below to begin video-only capture.</p>
            )}
            {cameraState === "requesting" && (
              <p>Requesting webcam permission from your browser...</p>
            )}
            {(cameraState === "denied" || cameraState === "unavailable") && (
              <div>
                <p style={{ color: "#fecaca", fontWeight: 600 }}>
                  {cameraError || "Camera is unavailable."}
                </p>
                <button type="button" className="btn btn-teal" onClick={onRetryCamera}>
                  Retry Camera Access
                </button>
              </div>
            )}
          </div>
        )}
      </div>

      <p className="muted" style={{ fontSize: "0.82rem", marginTop: "0.6rem", marginBottom: 0 }}>
        Preview is mirrored for comfort; unmirrored {videoDimensions?.width || 640}×{videoDimensions?.height || 480} frames are sent over WebSocket without audio or storage.
      </p>
    </section>
  );
}
