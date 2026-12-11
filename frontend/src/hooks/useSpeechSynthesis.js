import { useCallback, useEffect, useMemo, useState } from "react";

export function useSpeechSynthesis() {
  const supported =
    typeof window !== "undefined" && "speechSynthesis" in window;

  const [voices, setVoices] = useState([]);
  const [selectedVoiceUri, setSelectedVoiceUri] = useState("");
  const [rate, setRate] = useState(1.0);
  const [speaking, setSpeaking] = useState(false);

  useEffect(() => {
    if (!supported) return undefined;
    const loadVoices = () => {
      const all = window.speechSynthesis.getVoices() || [];
      const english = all.filter((v) =>
        (v.lang || "").toLowerCase().startsWith("en")
      );
      const list = english.length > 0 ? english : all;
      setVoices(list);
      if (!selectedVoiceUri && list.length > 0) {
        const preferred =
          list.find((v) => v.lang === "en-IN") ||
          list.find((v) => v.lang.startsWith("en")) ||
          list[0];
        setSelectedVoiceUri(preferred.voiceURI);
      }
    };
    loadVoices();
    window.speechSynthesis.addEventListener("voiceschanged", loadVoices);
    return () => {
      window.speechSynthesis.removeEventListener("voiceschanged", loadVoices);
    };
  }, [supported, selectedVoiceUri]);

  const activeVoice = useMemo(
    () => voices.find((v) => v.voiceURI === selectedVoiceUri) || null,
    [voices, selectedVoiceUri]
  );

  const speak = useCallback(
    (text) => {
      if (!supported || !text || !text.trim()) return false;
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      if (activeVoice) utterance.voice = activeVoice;
      utterance.rate = rate;
      utterance.onstart = () => setSpeaking(true);
      utterance.onend = () => setSpeaking(false);
      utterance.onerror = () => setSpeaking(false);
      window.speechSynthesis.speak(utterance);
      return true;
    },
    [supported, activeVoice, rate]
  );

  const stop = useCallback(() => {
    if (!supported) return;
    window.speechSynthesis.cancel();
    setSpeaking(false);
  }, [supported]);

  useEffect(() => {
    return () => {
      if (supported) window.speechSynthesis.cancel();
    };
  }, [supported]);

  return {
    supported,
    voices,
    selectedVoiceUri,
    setSelectedVoiceUri,
    rate,
    setRate,
    speaking,
    speak,
    stop
  };
}
