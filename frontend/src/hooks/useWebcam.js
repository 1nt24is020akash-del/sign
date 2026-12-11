import { useCallback, useEffect, useRef, useState } from "react";

export function useWebcam() {
  const videoRef = useRef(null);
  const captureCanvasRef = useRef(null);
  const streamRef = useRef(null);

  const [cameraState, setCameraState] = useState("inactive"); // inactive | requesting | ready | denied | unavailable
  const [cameraError, setCameraError] = useState(null);
  const [videoDimensions, setVideoDimensions] = useState({ width: 640, height: 480 });

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraState("inactive");
  }, []);

  const enableCamera = useCallback(async () => {
    setCameraError(null);
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraState("unavailable");
      setCameraError(
        "Browser MediaDevices API is unavailable. Use HTTPS or localhost in a modern browser."
      );
      return false;
    }

    setCameraState("requesting");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          frameRate: { ideal: 30 }
        },
        audio: false
      });

      streamRef.current = stream;
      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        await new Promise((resolve) => {
          if (video.readyState >= 1 && video.videoWidth > 0) {
            resolve();
            return;
          }
          const onMeta = () => {
            video.removeEventListener("loadedmetadata", onMeta);
            resolve();
          };
          video.addEventListener("loadedmetadata", onMeta);
          window.setTimeout(resolve, 1500);
        });
        await video.play().catch(() => {});
        if (video.videoWidth > 0 && video.videoHeight > 0) {
          setVideoDimensions({ width: video.videoWidth, height: video.videoHeight });
        }
      }
      setCameraState("ready");
      return true;
    } catch (err) {
      const name = err?.name || "";
      if (name === "NotAllowedError" || name === "PermissionDeniedError") {
        setCameraState("denied");
        setCameraError(
          "Camera permission was denied. Allow camera access in your browser site settings and try again."
        );
      } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
        setCameraState("unavailable");
        setCameraError(
          "No camera device was found. Connect a standard webcam and retry."
        );
      } else {
        setCameraState("unavailable");
        setCameraError(err?.message || "Unable to access camera.");
      }
      return false;
    }
  }, []);

  const captureJpegBytes = useCallback(async (quality = 0.75) => {
    const video = videoRef.current;
    if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
      return null;
    }
    if (!captureCanvasRef.current) {
      captureCanvasRef.current = document.createElement("canvas");
    }
    const canvas = captureCanvasRef.current;
    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      setVideoDimensions({ width: video.videoWidth, height: video.videoHeight });
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;

    // Draw unmirrored frame for model input consistency
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) =>
      canvas.toBlob(resolve, "image/jpeg", quality)
    );
    if (!blob) return null;
    return new Uint8Array(await blob.arrayBuffer());
  }, []);

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
      }
    };
  }, []);

  return {
    videoRef,
    videoDimensions,
    cameraState,
    cameraError,
    enableCamera,
    stopCamera,
    captureJpegBytes
  };
}
