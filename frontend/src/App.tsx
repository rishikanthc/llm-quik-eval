import { useState, useCallback, useEffect, useRef } from "react";
import { ModelSelector } from "./components/ModelSelector";
import { SamplingConfig } from "./components/SamplingConfig";
import { EvalRunner } from "./components/EvalRunner";
import { ResultsView } from "./components/ResultsView";
import { useEvalWebSocket } from "./hooks/useWebSocket";
import type {
  AppScreen,
  SamplingParams,
  EvalResult,
  WSMessage,
  Category,
} from "./types";
import { DEFAULT_PARAMS } from "./types";

interface RunProgress {
  currentCategory: string;
  currentTask: string;
  currentTaskIndex: number;
  totalTasks: number;
  completedTasks: number;
  streamOutput: string;
  tokensPerSec: number;
  latencyMs: number;
  tokensGenerated: number;
  categoryProgress: Record<string, { done: number; total: number; skipped: number; score?: number }>;
}

const INITIAL_PROGRESS: RunProgress = {
  currentCategory: "",
  currentTask: "",
  currentTaskIndex: 0,
  totalTasks: 0,
  completedTasks: 0,
  streamOutput: "",
  tokensPerSec: 0,
  latencyMs: 0,
  tokensGenerated: 0,
  categoryProgress: {},
};

function App() {
  const [screen, setScreen] = useState<AppScreen>("setup");
  const [model, setModel] = useState("");
  const [systemPrompt, setSystemPrompt] = useState("");
  const [params, setParams] = useState<SamplingParams>(DEFAULT_PARAMS);
  const [selectedCategories, setSelectedCategories] = useState<string[]>([]);
  const [evalResult, setEvalResult] = useState<EvalResult | null>(null);
  const [progress, setProgress] = useState<RunProgress>(INITIAL_PROGRESS);
  const [categories, setCategories] = useState<Category[]>([]);
  const [categoriesLoading, setCategoriesLoading] = useState(true);
  const [error, setError] = useState("");

  // Elapsed timer
  const [elapsed, setElapsed] = useState(0);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    fetch("/api/categories")
      .then((r) => r.json())
      .then((data) => {
        const cats: Category[] = data.categories || [];
        setCategories(cats);
        setSelectedCategories(cats.map((c) => c.id));
      })
      .catch(() => setError("Failed to load categories"))
      .finally(() => setCategoriesLoading(false));
  }, []);

  const onMessage = useCallback((msg: WSMessage) => {
    switch (msg.type) {
      case "task_start":
        setProgress((p) => ({
          ...p,
          currentCategory: msg.category,
          currentTask: msg.taskName,
          currentTaskIndex: msg.taskIndex,
          streamOutput: "",
        }));
        break;
      case "token":
        setProgress((p) => ({
          ...p,
          streamOutput: p.streamOutput + msg.text,
        }));
        break;
      case "stats":
        setProgress((p) => ({
          ...p,
          tokensPerSec: msg.tokensPerSec,
          latencyMs: msg.latencyMs,
          tokensGenerated: msg.tokensGenerated,
        }));
        break;
      case "task_complete":
        setProgress((p) => {
          const catProg = { ...p.categoryProgress };
          if (catProg[msg.category]) {
            catProg[msg.category] = {
              ...catProg[msg.category],
              done: catProg[msg.category].done + 1,
              skipped: catProg[msg.category].skipped + (msg.skipped ? 1 : 0),
            };
          }
          return {
            ...p,
            completedTasks: p.completedTasks + 1,
            categoryProgress: catProg,
          };
        });
        break;
      case "category_complete":
        setProgress((p) => {
          const catProg = { ...p.categoryProgress };
          if (catProg[msg.category]) {
            catProg[msg.category] = {
              ...catProg[msg.category],
              score: msg.score,
            };
          }
          return { ...p, categoryProgress: catProg };
        });
        break;
      case "eval_complete":
        setEvalResult(msg.results);
        setScreen("results");
        break;
      case "error":
        setError(msg.message);
        setScreen("setup");
        break;
    }
  }, []);

  const { start, cancel, skip } = useEvalWebSocket(onMessage);

  // Manage elapsed timer based on screen
  useEffect(() => {
    if (screen === "running") {
      setElapsed(0);
      timerRef.current = setInterval(() => {
        setElapsed((e) => e + 1);
      }, 1000);
    } else {
      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
    }
    return () => {
      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [screen]);

  const handleStart = () => {
    if (!model || selectedCategories.length === 0) return;
    setError("");

    // Build category progress map with totals
    const catProg: Record<string, { done: number; total: number; skipped: number }> = {};
    let total = 0;
    for (const cat of categories) {
      if (selectedCategories.includes(cat.id)) {
        catProg[cat.id] = { done: 0, total: cat.task_count, skipped: 0 };
        total += cat.task_count;
      }
    }

    setProgress({ ...INITIAL_PROGRESS, totalTasks: total, categoryProgress: catProg });
    setEvalResult(null);
    setScreen("running");
    start(model, selectedCategories, params, systemPrompt);
  };

  const handleCancel = () => {
    cancel();
    setScreen("setup");
  };

  const handleReset = () => {
    setEvalResult(null);
    setScreen("setup");
  };

  const toggleCategory = (id: string) => {
    setSelectedCategories((prev) =>
      prev.includes(id) ? prev.filter((c) => c !== id) : [...prev, id]
    );
  };

  // --- Setup screen ---
  if (screen === "setup") {
    return (
      <div style={{ maxWidth: 640, margin: "0 auto", padding: "64px 24px" }}>
        <h1
          style={{
            fontSize: "1.75rem",
            fontWeight: 300,
            marginBottom: 48,
            letterSpacing: "-0.02em",
          }}
        >
          quik-eval
        </h1>

        {error && (
          <p style={{ color: "var(--error)", marginBottom: 24, fontSize: "0.875rem" }}>
            {error}
          </p>
        )}

        <ModelSelector value={model} onChange={setModel} />

        <div style={{ marginTop: 24 }}>
          <SystemPromptEditor value={systemPrompt} onChange={setSystemPrompt} />
        </div>

        {/* Category selection */}
        <div style={{ marginTop: 32 }}>
          <label
            style={{
              display: "block",
              fontSize: "0.75rem",
              textTransform: "uppercase",
              letterSpacing: "0.1em",
              color: "var(--text-secondary)",
              marginBottom: 12,
            }}
          >
            Categories
          </label>
          {categoriesLoading ? (
            <p style={{ color: "var(--text-secondary)", fontSize: "0.875rem" }}>
              Loading categories...
            </p>
          ) : (
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))",
                gap: 8,
              }}
            >
              {categories.map((cat) => (
                <label
                  key={cat.id}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 8,
                    padding: "10px 14px",
                    background: selectedCategories.includes(cat.id)
                      ? "var(--surface)"
                      : "transparent",
                    border: "1px solid #E5E5E5",
                    cursor: "pointer",
                    fontSize: "0.875rem",
                    transition: "background 0.15s ease",
                  }}
                >
                  <input
                    type="checkbox"
                    checked={selectedCategories.includes(cat.id)}
                    onChange={() => toggleCategory(cat.id)}
                    style={{ accentColor: "var(--accent)" }}
                  />
                  <span>{cat.name}</span>
                  <span
                    style={{
                      marginLeft: "auto",
                      fontSize: "0.75rem",
                      color: "var(--text-secondary)",
                    }}
                  >
                    {cat.task_count}
                  </span>
                </label>
              ))}
            </div>
          )}
        </div>

        <SamplingConfig categories={categories} params={params} onChange={setParams} />

        <button
          onClick={handleStart}
          disabled={!model || selectedCategories.length === 0}
          style={{
            marginTop: 40,
            width: "100%",
            padding: "14px 24px",
            fontSize: "1rem",
            fontWeight: 500,
            background:
              !model || selectedCategories.length === 0
                ? "#E5E5E5"
                : "var(--accent)",
            color:
              !model || selectedCategories.length === 0
                ? "var(--text-secondary)"
                : "#fff",
            border: "none",
            cursor:
              !model || selectedCategories.length === 0
                ? "not-allowed"
                : "pointer",
            transition: "background 0.15s ease",
          }}
        >
          Run Eval
        </button>
      </div>
    );
  }

  // --- Running screen ---
  if (screen === "running") {
    return (
      <div style={{ padding: "64px 24px" }}>
        <EvalRunner
          currentCategory={progress.currentCategory}
          currentTask={progress.currentTask}
          currentTaskIndex={progress.currentTaskIndex}
          totalTasks={progress.totalTasks}
          completedTasks={progress.completedTasks}
          streamOutput={progress.streamOutput}
          tokensPerSec={progress.tokensPerSec}
          latencyMs={progress.latencyMs}
          tokensGenerated={progress.tokensGenerated}
          elapsed={elapsed}
          categoryProgress={progress.categoryProgress}
          onSkip={skip}
          onCancel={handleCancel}
        />
      </div>
    );
  }

  // --- Results screen ---
  if (screen === "results" && evalResult) {
    return (
      <div style={{ padding: "64px 24px" }}>
        <ResultsView result={evalResult} onReset={handleReset} />
      </div>
    );
  }

  return null;
}

export default App;

function SystemPromptEditor({
  value,
  onChange,
}: {
  value: string;
  onChange: (value: string) => void;
}) {
  const [open, setOpen] = useState(false);

  return (
    <div>
      <button
        onClick={() => setOpen(!open)}
        style={{
          fontSize: "0.75rem",
          textTransform: "uppercase",
          letterSpacing: "0.1em",
          color: "var(--text-secondary)",
          padding: 0,
          display: "flex",
          alignItems: "center",
          gap: 8,
        }}
      >
        <span style={{ fontSize: "0.6rem" }}>{open ? "\u25BC" : "\u25B6"}</span>
        System Prompt
      </button>
      {open && (
        <div style={{ marginTop: 12 }}>
          <textarea
            value={value}
            onChange={(e) => onChange(e.target.value)}
            placeholder="Optional. If set, this will be prepended to each eval task's system prompt."
            rows={6}
            style={{
              width: "100%",
              padding: "12px 16px",
              fontSize: "0.9375rem",
              background: "var(--surface)",
              border: "1px solid #E5E5E5",
              color: "var(--text)",
              outline: "none",
              resize: "vertical",
              fontFamily: "inherit",
              lineHeight: 1.5,
            }}
          />
        </div>
      )}
    </div>
  );
}
