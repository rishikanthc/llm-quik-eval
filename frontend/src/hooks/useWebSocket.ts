import { useRef, useCallback } from "react";
import type { WSMessage, SamplingParams } from "../types";

export function useEvalWebSocket(onMessage: (msg: WSMessage) => void) {
  const wsRef = useRef<WebSocket | null>(null);

  const start = useCallback(
    (model: string, categories: string[], samplingParams: SamplingParams, systemPrompt: string) => {
      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(`${protocol}//${window.location.host}/ws/eval`);
      wsRef.current = ws;

      ws.onopen = () => {
        ws.send(JSON.stringify({ type: "start_eval", model, categories, samplingParams, systemPrompt }));
      };
      ws.onmessage = (e) => {
        const msg: WSMessage = JSON.parse(e.data);
        onMessage(msg);
      };
      ws.onerror = () => onMessage({ type: "error", message: "WebSocket connection error" });
      ws.onclose = () => { wsRef.current = null; };
    },
    [onMessage]
  );

  const cancel = useCallback(() => {
    wsRef.current?.send(JSON.stringify({ type: "cancel_eval" }));
    wsRef.current?.close();
    wsRef.current = null;
  }, []);

  const skip = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "skip_task" }));
    }
  }, []);

  return { start, cancel, skip };
}
