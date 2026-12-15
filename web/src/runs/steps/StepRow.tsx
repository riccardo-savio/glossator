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

interface Props {
  step: RunStep;
  onOpenChunk: OpenChunk;
  // Both given: the parent owns the open state (the run graph opens rows). Neither: the row
  // keeps its own.
  open?: boolean;
  onToggle?: () => void;
}

export function StepRow({ step, onOpenChunk, open: openProp, onToggle }: Props) {
  const [openState, setOpenState] = useState(false);
  const controlled = openProp !== undefined && onToggle !== undefined;
  const open = controlled ? openProp : openState;
  const toggle = controlled ? onToggle : () => setOpenState((o) => !o);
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
    <li
      className="step"
      data-ok={step.ok ? undefined : "false"}
      data-route={route}
      data-step-index={step.index}
    >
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
          onClick={toggle}
        >
          {open ? "▾" : "▸"}
        </button>
      </div>
      {open && <StepDetail step={step} onOpenChunk={onOpenChunk} />}
    </li>
  );
}
