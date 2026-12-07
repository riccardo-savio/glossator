from tests.fakes import CitingChat, ScriptedChat

from glossator.config import Settings
from glossator.eval.datasets import EvalItem
from glossator.eval.judge import JudgeVerdict, get_judge_model, judge_answer
from glossator.inference.openai_compat import OpenAIChat


def item(reference: str = "art. 6") -> EvalItem:
    return EvalItem(
        id="q1",
        corpus_id="gdpr",
        question="Qual e la base giuridica?",
        reference_answer=reference,
        gold_section_keys=["art-6"],
    )


def test_judge_without_sources_has_no_faithfulness():
    chat = ScriptedChat([{"correct": True, "faithful": True, "rationale": "r"}])
    correct, faithful, usage = judge_answer(chat, item(reference="art. 6"), "risposta", [])
    assert correct is True and faithful is None and usage.calls == 1
    assert "art. 6" in chat.received[0][-1]["content"]


def test_judge_with_sources_reports_faithfulness_and_shows_sources():
    chat = ScriptedChat([{"correct": False, "faithful": True, "rationale": "r"}])
    correct, faithful, _ = judge_answer(
        chat, item(), "risposta", [("Art. 6", "Il trattamento e lecito")]
    )
    assert (correct, faithful) == (False, True)
    prompt = chat.received[0][-1]["content"]
    assert "Art. 6" in prompt and "Il trattamento e lecito" in prompt


def test_fake_chat_returns_verdict():
    verdict, _ = CitingChat().complete_json([{"role": "user", "content": "x"}], JudgeVerdict)
    assert verdict.correct and verdict.faithful


def _settings(**kw) -> Settings:
    return Settings(
        database_url="postgresql://x",
        llm_base_url="http://llm.invalid/v1",
        llm_model="m",
        embed_base_url="http://e.invalid/v1",
        embed_model="e",
        embed_dim=8,
        **kw,
    )


def test_get_judge_model_uses_factory_or_judge_model():
    s = _settings(GLOSSATOR_CHAT_FACTORY="tests.fakes:fake_chat_factory")
    assert isinstance(get_judge_model(s), CitingChat)
    chat = get_judge_model(_settings(eval_judge_model="judge-x"))
    assert isinstance(chat, OpenAIChat)
    assert chat._model == "judge-x"
