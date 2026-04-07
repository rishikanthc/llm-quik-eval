export interface SamplingParams {
  temperature: number;
  top_p: number;
  top_k: number;
  min_p: number;
  repeat_penalty: number;
  seed: number;
  category_output_budgets: Record<string, number>;
}

export const DEFAULT_CATEGORY_OUTPUT_BUDGETS: Record<string, number> = {
  structured_output: 192,
  information_extraction: 192,
  instruction_following: 256,
  arithmetic: 96,
  code_generation: 1536,
  table_query: 160,
  retrieval: 256,
  tool_selection: 224,
  formatting: 256,
};

export const DEFAULT_PARAMS: SamplingParams = {
  temperature: 0.1,
  top_p: 0.9,
  top_k: 40,
  min_p: 0.05,
  repeat_penalty: 1.1,
  seed: 42,
  category_output_budgets: DEFAULT_CATEGORY_OUTPUT_BUDGETS,
};

export interface Model {
  id: string;
  object: string;
}

export interface Category {
  id: string;
  name: string;
  description: string;
  task_count: number;
}

export interface TaskScore {
  score: number;
  details: Record<string, unknown>;
}

export interface TaskResult {
  category: string;
  task_index: number;
  task_name: string;
  prompt: string;
  response: string;
  expected: string;
  score: TaskScore;
  skipped: boolean;
  tokens_per_sec: number;
  latency_ms: number;
  tokens_generated: number;
}

export interface CategoryResult {
  category: string;
  score: number;
  task_results: TaskResult[];
}

export interface EvalResult {
  model: string;
  overall_score: number;
  category_results: CategoryResult[];
  sampling_params: SamplingParams;
}

export type WSMessage =
  | { type: "task_start"; category: string; taskIndex: number; taskName: string }
  | { type: "token"; text: string }
  | { type: "stats"; tokensPerSec: number; latencyMs: number; tokensGenerated: number }
  | { type: "task_complete"; category: string; taskIndex: number; score: number; skipped: boolean; response: string; expected: string; details: Record<string, unknown> }
  | { type: "category_complete"; category: string; score: number }
  | { type: "eval_complete"; overallScore: number; results: EvalResult }
  | { type: "error"; message: string };

export type AppScreen = "setup" | "running" | "results";
