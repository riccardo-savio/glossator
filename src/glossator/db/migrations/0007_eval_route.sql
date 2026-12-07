-- Routing decision of auto runs (NULL for the other strategies and for older evals).
ALTER TABLE eval_results
    ADD COLUMN route                text,
    ADD COLUMN route_reason         text,
    ADD COLUMN route_p_agent        double precision,
    ADD COLUMN router_prompt_tokens int;
