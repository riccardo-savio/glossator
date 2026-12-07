"""Draft evaluation questions with the LLM, for a human to review before use."""

import math
import random

import psycopg
from pydantic import BaseModel

from glossator.domain import Corpus, Section
from glossator.errors import ConfigError
from glossator.eval.datasets import EvalItem
from glossator.inference.base import ChatModel
from glossator.store.sections import articles_with_references, corpus_articles, section_text_tree

_LANGUAGE_NAMES = {"it": "Italian", "en": "English"}
_MAX_TEXT_CHARS = 6000


class DraftQuestion(BaseModel):
    question: str
    reference_answer: str


def _messages(corpus: Corpus, texts: list[str]) -> list[dict]:
    language = _LANGUAGE_NAMES[corpus.language]
    if len(texts) == 2:
        task = (
            "Write one question that can only be answered by using BOTH articles below, "
            "together with its reference answer."
        )
    else:
        task = "Write one question answered by the article below, with its reference answer."
    system = (
        f"You draft evaluation questions for a legal retrieval system ({corpus.name}). {task} "
        f"The question must be self-contained (no mention of 'the article'), in {language}; "
        f"the answer must be short, factual and in {language}, based only on the text. "
        'Answer in JSON: {"question": string, "reference_answer": string}.'
    )
    user = "\n\n".join(
        f"<article {i}>\n{t[:_MAX_TEXT_CHARS]}\n</article {i}>" for i, t in enumerate(texts, 1)
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def draft_questions(
    conn: psycopg.Connection, chat: ChatModel, corpus: Corpus, n: int, seed: int = 0
) -> list[EvalItem]:
    """About half the questions need two articles linked by a reference, the rest one article."""
    rng = random.Random(seed)
    pairs = articles_with_references(conn, corpus.id)
    articles = corpus_articles(conn, corpus.id)
    if not articles:
        raise ConfigError(f"corpus {corpus.id!r} has no articles to draft questions from")
    n_pairs = min(math.ceil(n / 2), len(pairs))
    n_single = min(n - n_pairs, len(articles))
    groups: list[tuple[list[Section], str]] = [
        (list(p), "reference") for p in rng.sample(pairs, n_pairs)
    ] + [([a], "single") for a in rng.sample(articles, n_single)]
    items: list[EvalItem] = []
    for i, (sections, tag) in enumerate(groups):
        texts = [section_text_tree(conn, s.id) for s in sections]
        draft, _ = chat.complete_json(_messages(corpus, texts), DraftQuestion)
        items.append(
            EvalItem(
                id=f"{corpus.id}-{i:03d}",
                corpus_id=corpus.id,
                question=draft.question.strip(),
                reference_answer=draft.reference_answer.strip(),
                gold_section_keys=[s.key for s in sections],
                tags=[tag],
            )
        )
    return items
