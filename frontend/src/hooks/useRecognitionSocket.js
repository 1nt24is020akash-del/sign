import { useCallback, useEffect, useRef, useState } from "react";
import { buildWebSocketUrl } from "../services/api";
import { encodeBinaryFrame } from "../utils/frameProtocol";

const MAX_PENDING_BYTES = 512 * 1024; // backpressure cap

export function useRecognitionSocket(onServerMessage) {
  const wsRef = useRef(null);
  const seqRef = useRef(0);
  const pendingControlsRef = useRef([]);
  const intentionalCloseRef = useRef(false);
  const reconnectTimerRef = useRef(null);
  const mountedRef = useRef(true);
  const onMessageRef = useRef(onServerMessage);
  onMessageRef.current = onServerMessage;

  const [connectionState, setConnectionState] = useState("disconnected"); // connecting | connected | disconnected | error
  const [socketError, setSocketError] = useState(null);

  const connect = useCallback(() => {
    if (reconnectTimerRef.current) {
      window.clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }

    if (
      wsRef.current &&
      (wsRef.current.readyState === WebSocket.OPEN ||
        wsRef.current.readyState === WebSocket.CONNECTING)
    ) {
      return;
    }

    intentionalCloseRef.current = false;
    setConnectionState("connecting");
    setSocketError(null);
    const ws = new WebSocket(buildWebSocketUrl());
    ws.binaryType = "arraybuffer";
    wsRef.current = ws;

    ws.onopen = () => {
      if (!mountedRef.current || wsRef.current !== ws) {
        ws.close();
        return;
      }
      setConnectionState("connected");
      setSocketError(null);
      const queued = pendingControlsRef.current.splice(0);
      for (const payload of queued) {
        ws.send(JSON.stringify(payload));
      }
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        onMessageRef.current?.(data);
      } catch {
        // Ignore malformed server frames gracefully
      }
    };

    ws.onerror = () => {
      if (wsRef.current !== ws) return;
      setConnectionState("error");
      setSocketError("WebSocket connection error. Verify FastAPI backend is running.");
    };

    ws.onclose = () => {
      if (wsRef.current !== ws) return;
      wsRef.current = null;
      setConnectionState((prev) => (prev === "error" ? "error" : "disconnected"));
      if (mountedRef.current && !intentionalCloseRef.current) {
        reconnectTimerRef.current = window.setTimeout(() => {
          if (mountedRef.current) connect();
        }, 1500);
      }
    };
  }, []);

  const disconnect = useCallback(() => {
    intentionalCloseRef.current = true;
    if (reconnectTimerRef.current) {
      window.clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    pendingControlsRef.current = [];
    const ws = wsRef.current;
    wsRef.current = null;
    if (ws) {
      ws.close();
    }
    setConnectionState("disconnected");
  }, []);

  const sendControl = useCallback((payload) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
      return true;
    }
    if (ws && ws.readyState === WebSocket.CONNECTING) {
      pendingControlsRef.current.push(payload);
      return true;
    }
    return false;
  }, []);

  const sendFrame = useCallback((jpegBytes) => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return false;
    if (ws.bufferedAmount > MAX_PENDING_BYTES) {
      // Drop frame locally under backpressure
      return false;
    }
    seqRef.current += 1;
    const buffer = encodeBinaryFrame(seqRef.current, performance.now(), jpegBytes);
    ws.send(buffer);
    return true;
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      intentionalCloseRef.current = true;
      if (reconnectTimerRef.current) {
        window.clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
      const ws = wsRef.current;
      wsRef.current = null;
      if (ws) ws.close();
    };
  }, []);

  return {
    connectionState,
    socketError,
    connect,
    disconnect,
    sendControl,
    sendFrame
  };
}
