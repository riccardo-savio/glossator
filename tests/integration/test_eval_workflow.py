"""The durable evaluation workflow: one ask run per question × strategy × profile, scored."""

from pathlib import Path

import pytest
from dbos import DBOS, SetWorkflowID
from tests.helpers import GDPR_ITEMS, glossator

from glossator.errors import ConfigError
from glossator.eval.datasets import EvalItem, load_dataset
from glossator.eval.store import count_results, list_evals, load_results, save_eval_run
from glossator.eval.workflow import EvalConfig, EvalSummary, child_run_id, eval_wf

pytestmark = pytest.mark.integration


@pytest.fixture
def gdpr_items():
    return load_dataset(f"file:{GDPR_ITEMS}", None, Path(".")).items


def ask_runs(prefix: str) -> list:
    return DBOS.list_workflows(
        workflow_id_prefix=prefix, name="ask_wf", load_input=False, load_output=False
    )


def test_eval_scores_every_question_strategy_pair(dbos_runtime, conn, indexed_gdpr):
    ds = load_dataset(f"file:{GDPR_ITEMS}", None, Path("."))
    cfg = EvalConfig(
        eval_id="e1",
        dataset=ds.name,
        kind=ds.kind,
        strategies=["dense", "hybrid+rerank"],
        profiles=["plain"],
    )
    summary = eval_wf(cfg, ds.items)
    assert summary == EvalSummary(eval_id="e1", runs=4, failed=0)
    rows = load_results(conn, ["e1"])
    assert len(rows) == 4 and all(
        r.ok and r.correct is True and r.exact_match is None for r in rows
    )
    assert all(
        r.overhead_ms >= 0 and r.run_id == child_run_id("e1", r.question_id, r.strategy, "plain")
        for r in rows
    )
    assert {(r.question_id, r.strategy) for r in rows} == {
        (q, s) for q in ("gdpr-001", "gdpr-002") for s in ("dense", "hybrid+rerank")
    }
    for r in rows:
        assert r.error is None and r.answer == "fake answer" and r.faithful is True
        assert 0 <= r.support_recall <= 1 and r.chunks_seen > 0 and r.citations == 1
        assert r.llm_calls > 0 and r.prompt_tokens > 0 and r.latency_ms > 0
        assert r.corpus_id == "gdpr" and r.tags == ["single"] and r.f1 is None
    assert count_results(conn, "e1") == 4
    assert ("e1", ds.name, 4) in [(i, d, n) for i, d, _, n in list_evals(conn)]


def test_benchmark_scores_answers_without_the_judge(dbos_runtime, conn, indexed_gdpr, gdpr_items):
    cfg = EvalConfig(
        eval_id="e4", dataset="x", kind="benchmark", strategies=["dense"], profiles=["plain"]
    )
    assert eval_wf(cfg, gdpr_items) == EvalSummary(eval_id="e4", runs=2, failed=0)
    rows = load_results(conn, ["e4"])
    assert all(r.exact_match == 0.0 and r.f1 is not None for r in rows)
    assert all(r.correct is None and r.faithful is None for r in rows)
    # the ask runs were asked for a short answer
    (status,) = DBOS.list_workflows(workflow_ids=[child_run_id("e4", "gdpr-001", "dense", "plain")])
    assert status.input["args"][0].answer_format == "short"


def test_same_name_reuses_runs(dbos_runtime, conn, indexed_gdpr, gdpr_items):
    cfg = EvalConfig(
        eval_id="e2", dataset="x", kind="judged", strategies=["dense"], profiles=["plain"]
    )
    with SetWorkflowID("e2"):
        first = eval_wf(cfg, gdpr_items)
    with SetWorkflowID("e2"):
        second = eval_wf(cfg, gdpr_items)
    assert first == second == EvalSummary(eval_id="e2", runs=2, failed=0)
    assert len(ask_runs("e2:")) == 2
    assert count_results(conn, "e2") == 2


def test_same_name_different_config_is_rejected(dbos_runtime, conn):
    save_eval_run(conn, "e5", "x", "judged", {"strategies": ["dense"]})
    save_eval_run(conn, "e5", "x", "judged", {"strategies": ["dense"]})  # same: no-op
    with pytest.raises(ConfigError, match="already exists with a different configuration"):
        save_eval_run(conn, "e5", "x", "judged", {"strategies": ["hybrid"]})


def test_failed_ask_is_recorded_and_eval_continues(dbos_runtime, conn, indexed_gdpr, gdpr_items):
    items = [
        *gdpr_items,
        EvalItem(
            id="boom",
            corpus_id="gdpr",
            question="FAIL_ME consenso",
            reference_answer="r",
            gold_section_keys=["art-7"],
        ),
    ]
    summary = eval_wf(
        EvalConfig(
            eval_id="e3", dataset="x", kind="judged", strategies=["dense"], profiles=["plain"]
        ),
        items,
    )
    assert summary == EvalSummary(eval_id="e3", runs=3, failed=1)
    (failed,) = [r for r in load_results(conn, ["e3"]) if not r.ok]
    assert failed.question_id == "boom" and "LLMOutputError" in failed.error
    assert failed.support_recall is None and failed.answer is None and failed.overhead_ms is None
    assert failed.run_id == child_run_id("e3", "boom", "dense", "plain")


def test_cli_rejects_missing_profile(env_with_indexed_gdpr):
    out = glossator(
        "eval", "run", f"file:{GDPR_ITEMS}", "--profile", "contextual", env=env_with_indexed_gdpr
    )
    assert out.returncode == 2 and "no chunks for profile 'contextual'" in out.stderr


def test_cli_runs_an_eval_and_reports_it_again_by_name(env_with_indexed_gdpr):
    env = env_with_indexed_gdpr
    args = ("eval", "run", f"file:{GDPR_ITEMS}", "--strategy", "dense", "--name", "cli1")
    first = glossator(*args, env=env)
    assert first.returncode == 0, first.stdout + first.stderr
    assert "eval cli1" in first.stderr
    summary = "eval cli1: 2 runs, 0 failed; see glossator eval report cli1"
    assert summary in first.stdout
    again = glossator(*args, env=env)
    assert again.returncode == 0 and summary in again.stdout
    runs = glossator("runs", "list", "--json", env=env)
    assert runs.stdout.count('"cli1:') == 2  # no new ask run the second time


def test_judge_failure_keeps_the_run_and_is_counted(dbos_runtime, conn, indexed_gdpr, gdpr_items):
    items = [
        *gdpr_items,
        EvalItem(
            id="nojudge",
            corpus_id="gdpr",
            question="UNJUDGEABLE consenso",
            reference_answer="r",
            gold_section_keys=["art-7"],
        ),
    ]
    cfg = EvalConfig(
        eval_id="e6", dataset="x", kind="judged", strategies=["dense"], profiles=["plain"]
    )
    assert eval_wf(cfg, items) == EvalSummary(eval_id="e6", runs=3, failed=0, unjudged=1)
    (row,) = [r for r in load_results(conn, ["e6"]) if r.question_id == "nojudge"]
    assert row.ok and row.correct is None and row.faithful is None
    assert row.error.startswith("judge failed: LLMOutputError")
    assert row.support_recall is not None and row.answer == "fake answer"


def test_invalid_asks_fail_before_any_run(dbos_runtime, conn, indexed_gdpr, gdpr_items):
    items = [
        *gdpr_items,
        EvalItem(
            id="blank",
            corpus_id="gdpr",
            question="  ",
            reference_answer="r",
            gold_section_keys=["art-7"],
        ),
    ]
    cfg = EvalConfig(
        eval_id="e7", dataset="x", kind="judged", strategies=["dense"], profiles=["plain"]
    )
    with pytest.raises(ConfigError, match="item 'blank'"):
        eval_wf(cfg, items)
    assert ask_runs("e7:") == []


def test_cli_rejects_invalid_asks_before_starting(env_with_indexed_gdpr, tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        GDPR_ITEMS.read_text()
        + '{"id": "blank", "corpus_id": "gdpr", "question": " ", "reference_answer": "r",'
        ' "gold_section_keys": ["art-7"]}\n'
    )
    out = glossator(
        "eval",
        "run",
        f"file:{bad}",
        "--strategy",
        "dense",
        "--name",
        "bad1",
        env=env_with_indexed_gdpr,
    )
    assert out.returncode == 2 and "item 'blank'" in out.stderr, out.stderr
    assert "eval bad1" not in out.stderr  # nothing was started
    runs = glossator("runs", "list", "--json", env=env_with_indexed_gdpr)
    assert '"bad1:' not in runs.stdout


def test_cli_shows_unjudged_runs(env_with_indexed_gdpr, tmp_path):
    items = tmp_path / "items.jsonl"
    items.write_text(
        GDPR_ITEMS.read_text()
        + '{"id": "nojudge", "corpus_id": "gdpr", "question": "UNJUDGEABLE consenso",'
        ' "reference_answer": "r", "gold_section_keys": ["art-7"]}\n'
    )
    out = glossator(
        "eval",
        "run",
        f"file:{items}",
        "--strategy",
        "dense",
        "--name",
        "uj1",
        env=env_with_indexed_gdpr,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert "eval uj1: 3 runs, 0 failed, 1 unjudged; see glossator eval report uj1" in out.stdout


def test_cli_eval_report_and_list(env_with_indexed_gdpr):
    env = env_with_indexed_gdpr
    ran = glossator(
        "eval", "run", f"file:{GDPR_ITEMS}", "--strategy", "dense", "--name", "e-cli", env=env
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr
    report = glossator("eval", "report", "e-cli", env=env)
    assert report.returncode == 0, report.stderr
    assert (
        "| dataset | strategy | profile | n | err | recall | EM | F1 | correct | faithful"
        " | cit. valid | tok in | tok out | LLM calls | steps | p50 latency (s)"
        " | p50 DBOS overhead (ms) |"
    ) in report.stdout
    assert "| gdpr_items | dense | plain |" in report.stdout
    assert "| corpus | profile | embedding tokens |" in report.stdout
    latest = glossator("eval", "report", "--price-in", "1", "--price-out", "2", env=env)
    assert latest.returncode == 0 and "USD/q" in latest.stdout
    lone = glossator("eval", "report", "e-cli", "--price-in", "1", env=env)
    assert lone.returncode == 2
    missing = glossator("eval", "report", "nope", env=env)
    assert missing.returncode == 2 and "not found" in missing.stderr
    listing = glossator("eval", "list", env=env)
    assert listing.returncode == 0 and "e-cli" in listing.stdout


def test_eval_saves_route_of_auto_runs(
    dbos_runtime, conn, indexed_gdpr, gdpr_items, scripted_router
):
    scripted_router.decisions = [
        {
            "route": "answer",
            "reason": "basta",
            "p_agent": 0.2,
            "usage": {"prompt_tokens": 11, "calls": 1},
        }
    ] * 2
    cfg = EvalConfig(
        eval_id="e-auto", dataset="d", kind="judged", strategies=["auto"], profiles=["plain"]
    )
    eval_wf(cfg, gdpr_items)
    rows = load_results(conn, ["e-auto"])
    assert len(rows) == 2 and all(r.ok for r in rows)
    assert all(
        (r.route, r.route_reason, r.route_p_agent, r.router_prompt_tokens)
        == ("answer", "basta", 0.2, 11)
        for r in rows
    )
    assert all(r.router == "tests.fakes:fake_router_factory" for r in rows)


def test_cli_eval_run_skip_drops_first_questions(env_with_indexed_gdpr):
    env = env_with_indexed_gdpr
    out = glossator(
        "eval",
        "run",
        f"file:{GDPR_ITEMS}",
        "--strategy",
        "dense",
        "--skip",
        "1",
        "--name",
        "sk",
        env=env,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert "eval sk: 1 runs" in out.stdout
