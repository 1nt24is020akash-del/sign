import React from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { vi } from "vitest";
import { AppRoutes } from "../App";
import { TranslatorProvider } from "../context/TranslatorContext";

function renderAt(path = "/") {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <TranslatorProvider>
        <AppRoutes />
      </TranslatorProvider>
    </MemoryRouter>
  );
}

let wsInstance;

beforeEach(() => {
  global.fetch = vi.fn((url) => {
    if (String(url).includes("/api/models/status")) {
      return Promise.resolve({
        ok: true,
        json: () =>
          Promise.resolve({
            overall_status: "unavailable",
            continuous_model: { status: "unavailable", detail: "Missing BiGRU checkpoint." },
            fingerspelling_primary: { status: "unavailable", detail: "Missing RF weights." },
            fingerspelling_specialists: { status: "unavailable", detail: "0/7 specialists loaded." }
          })
      });
    }
    if (String(url).includes("/api/vocabulary")) {
      return Promise.resolve({
        ok: true,
        json: () =>
          Promise.resolve({
            continuous: { available: false, status: "unavailable", dataset: "ISL-CSLTR", total_glosses: 0, labels: [], note: "No weights." },
            fingerspelling: { available: false, status: "unavailable", dataset: "RealSign ISL", total_classes: 0, labels: [], specialist_groups: {}, note: "No weights." }
          })
      });
    }
    if (String(url).includes("/api/translate")) {
      return Promise.resolve({
        ok: true,
        json: () => Promise.resolve({ translated_text: "I want Apple." })
      });
    }
    return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
  });

  wsInstance = {
    readyState: 1,
    bufferedAmount: 0,
    send: vi.fn(),
    close: vi.fn(),
    onmessage: null,
    onopen: null,
    onerror: null,
    onclose: null
  };
  const MockWebSocket = vi.fn(() => wsInstance);
  MockWebSocket.OPEN = 1;
  MockWebSocket.CONNECTING = 0;
  global.WebSocket = MockWebSocket;
});

test("renders home page and navigates to all core pages", async () => {
  renderAt("/");
  expect(
    screen.getByText(/Bridging Communication Through Indian Sign Language/i)
  ).toBeInTheDocument();

  fireEvent.click(screen.getAllByRole("link", { name: /^Vocabulary$/i })[0]);
  expect(screen.getByRole("heading", { name: /Supported Vocabulary/i })).toBeInTheDocument();

  fireEvent.click(screen.getByRole("link", { name: /^How It Works$/i }));
  expect(screen.getByRole("heading", { name: /How It Works/i })).toBeInTheDocument();

  fireEvent.click(screen.getByRole("link", { name: /^Help$/i }));
  expect(screen.getByRole("heading", { name: /Instructions & Troubleshooting/i })).toBeInTheDocument();

  fireEvent.click(screen.getByRole("link", { name: /^About$/i }));
  expect(screen.getByRole("heading", { name: /About the Project/i })).toBeInTheDocument();
});

test("translator page handles mode switch, letter confirmation, repeated letters, copy, and fullscreen", async () => {
  Object.assign(navigator, {
    clipboard: { writeText: vi.fn().mockResolvedValue(undefined) }
  });

  renderAt("/translator");
  await waitFor(() => {
    expect(screen.getByText(/Missing BiGRU checkpoint/i)).toBeInTheDocument();
  });

  const fsTab = screen.getByRole("tab", { name: /^Fingerspelling$/i });
  fireEvent.click(fsTab);
  expect(
    screen.getByRole("heading", { name: /Adaptive Fingerspelling Fallback/i })
  ).toBeInTheDocument();

  await act(async () => {
    wsInstance.onmessage({
      data: JSON.stringify({
        type: "letter_prediction",
        mode: "fingerspelling",
        status: "awaiting_confirmation",
        prediction_id: "p-1",
        letter: "P",
        confidence: 0.91
      })
    });
  });

  expect(screen.getByRole("button", { name: /^Confirm Letter$/i })).not.toBeDisabled();
  fireEvent.click(screen.getByRole("button", { name: /^Confirm Letter$/i }));
  expect(wsInstance.send).toHaveBeenCalledWith(
    JSON.stringify({ type: "confirm_letter", prediction_id: "p-1" })
  );

  // Low-confidence prediction warns before confirming
  await act(async () => {
    wsInstance.onmessage({
      data: JSON.stringify({
        type: "letter_prediction",
        mode: "fingerspelling",
        status: "low_confidence",
        prediction_id: "p-low",
        letter: "Z",
        confidence: 0.36,
        is_low_confidence: true
      })
    });
  });
  expect(screen.getByRole("button", { name: /Confirm Anyway \(Low Conf\.\)/i })).toBeInTheDocument();

  await act(async () => {
    wsInstance.onmessage({
      data: JSON.stringify({
        type: "state_update",
        mode: "fingerspelling",
        confirmed_letters: ["A", "P", "P", "L", "E"],
        committed_tokens: [
          { value: "I", source: "continuous", confirmed: true, timestamp: 1 },
          { value: "WANT", source: "continuous", confirmed: true, timestamp: 2 }
        ],
        translated_text: "I want."
      })
    });
  });

  expect(screen.getByText(/A P P L E/i)).toBeInTheDocument();
  expect(screen.getByText("I want.")).toBeInTheDocument();

  fireEvent.click(screen.getByRole("button", { name: /^Add Word$/i }));
  expect(wsInstance.send).toHaveBeenCalledWith(JSON.stringify({ type: "complete_word" }));

  fireEvent.click(screen.getByRole("button", { name: /^Copy$/i }));
  expect(navigator.clipboard.writeText).toHaveBeenCalledWith("I want.");

  fireEvent.click(screen.getByRole("button", { name: /^Full Screen$/i }));
  expect(screen.getByRole("dialog", { name: /Full screen communication display/i })).toBeInTheDocument();
});

test("camera permission denied shows actionable recovery message", async () => {
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: {
      getUserMedia: vi.fn().mockRejectedValue({ name: "NotAllowedError" })
    }
  });

  renderAt("/translator");
  fireEvent.click(screen.getByRole("button", { name: /Enable Camera/i }));

  await waitFor(() => {
    expect(screen.getByText(/Camera permission was denied/i)).toBeInTheDocument();
  });
});
