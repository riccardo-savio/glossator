import { useState } from "react";
import type { RunStep } from "../../api/types";
import { formatMs, formatTokens } from "../metrics";
import { stepLabel, type OpenChunk } from "./labels";
import { StepDetail } from "./StepDetail";

function RouteInline({ detail }: { detail: Record<string, unknown> }) {
  const { route, reason, p_agent: p } = detail;
  if (typeof route !== "string") return null;
  return (
    <span className="step-route">
      <strong>{route}</strong>
      {typeof reason === "string" && <> "{reason}"</>}
      {typeof p === "number" && <> p={p.toFixed(2)}</>}
    </span>
  );
}

export function StepRow({ step, onOpenChunk }: { step: RunStep; onOpenChunk: OpenChunk }) {
  const [open, setOpen] = useState(false);
  const tokens = step.usage ? step.usage.prompt_tokens + step.usage.completion_tokens : null;
  const label = stepLabel(step.name);
  // Colors the row by route (answer / agent) in the stylesheet.
  const route =
    step.name === "route_step" && typeof step.detail.route === "string"
      ? step.detail.route
      : undefined;
  // The inline route already carries the reason, so the generic summary is hidden.
  const inlineRoute = route !== undefined;
  return (
    <li className="step" data-ok={step.ok ? undefined : "false"} data-route={route}>
      <div className="step-head">
        <span className="step-index">{step.index}</span>
        <span className="step-label">{label}</span>
        {inlineRoute ? (
          <RouteInline detail={step.detail} />
        ) : (
          <span className="step-summary">{step.summary}</span>
        )}
        {step.latency_ms !== null && (
          <span className="step-latency">{formatMs(step.latency_ms)}</span>
        )}
        {tokens !== null && <span className="step-tokens">{formatTokens(tokens)} tok</span>}
        <button
          type="button"
          aria-expanded={open}
          aria-label={`${open ? "Collapse" : "Expand"} ${label} step ${step.index}`}
          onClick={() => setOpen((o) => !o)}
        >
          {open ? "▾" : "▸"}
        </button>
      </div>
      {open && <StepDetail step={step} onOpenChunk={onOpenChunk} />}
    </li>
  );
}
