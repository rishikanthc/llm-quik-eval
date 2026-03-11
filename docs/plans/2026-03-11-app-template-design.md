# App Template Design

**Goal:** Extract a reusable React/TypeScript frontend template from quik-eval for building LLM evaluation apps with the 3-screen pattern (setup → running → results), WebSocket streaming, and the quik-eval visual design.

**Scope:** Frontend only. No backend skeleton.

## Structure

```
app-template/
├── README.md
├── package.json
├── vite.config.ts
├── tsconfig.json
├── index.html
└── src/
    ├── main.tsx
    ├── App.tsx
    ├── types.ts
    ├── styles/global.css
    ├── hooks/useWebSocket.ts
    └── components/
        ├── ModelSelector.tsx
        ├── SamplingConfig.tsx
        ├── LiveStats.tsx
        ├── EvalRunner.tsx
        ├── ResultsView.tsx
        └── TaskDetail.tsx
```

## Key Design Decisions

- Remove all quik-eval-specific hardcoded values
- Types use generic names with `// CUSTOMIZE:` comments at extension points
- App.tsx is a working example with inline comments
- ResultsView derives labels from data instead of hardcoded mappings
- TaskDetail keeps code-gen detection but generalizes it
- README documents architecture, customization points, and how to add task types
