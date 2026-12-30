"""Multi-turn MetaQA Knowledge Graph sandbox environment.

Reuses normalization, bidirectional adjacency graph loading, and support-chain
verification conventions from the FDUROP MetaQA codebase (`metaqa_pilot_v2.py`
and `prepare_metaqa_link_probe.py`), extended for dynamic multi-turn `<search>`
interaction in Agentic RL.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

RELATION_ALIASES: dict[str, str] = {
    "directed_by": "directed_by",
    "directed by": "directed_by",
    "director": "directed_by",
    "directors": "directed_by",
    "starred_actors": "starred_actors",
    "starred actors": "starred_actors",
    "actor": "starred_actors",
    "actors": "starred_actors",
    "starred": "starred_actors",
    "written_by": "written_by",
    "written by": "written_by",
    "writer": "written_by",
    "writers": "written_by",
    "has_genre": "has_genre",
    "has genre": "has_genre",
    "genre": "has_genre",
    "release_year": "release_year",
    "release year": "release_year",
    "year": "release_year",
    "in_language": "in_language",
    "in language": "in_language",
    "language": "in_language",
    "has_tags": "has_tags",
    "has tags": "has_tags",
    "tag": "has_tags",
    "tags": "has_tags",
    "has_imdb_rating": "has_imdb_rating",
    "has_imdb_votes": "has_imdb_votes",
}

SEARCH_TAG_RE = re.compile(r"<search>\s*(.*?)\s*</search>", re.DOTALL | re.IGNORECASE)
ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
TOPIC_RE = re.compile(r"\[([^\]]+)\]")
TWO_HOP_SAME_ROLE_RE = re.compile(
    r"which (?:movies|films) (?:share|have) the same (director|actor) of \[([^\]]+)\]\s*\??",
    re.IGNORECASE,
)


def norm(text: str) -> str:
    """Case-fold and collapse whitespace (matches `metaqa_pilot_v2.py`)."""
    return " ".join(text.casefold().split())


def canonicalize_relation(rel: str | None) -> str | None:
    if not rel:
        return None
    cleaned = norm(rel).replace("-", "_")
    if cleaned in RELATION_ALIASES:
        return RELATION_ALIASES[cleaned]
    underscored = cleaned.replace(" ", "_")
    return RELATION_ALIASES.get(underscored, underscored)


@dataclass
class MetaQAExample:
    qid: int
    question: str
    topic: str
    gold: list[str]
    role: str | None = None  # "director" | "actor" | None


@dataclass
class SearchStepResult:
    raw_query: str
    entity: str
    relation: str | None
    facts: list[tuple[str, str, str]]
    observation_text: str
    valid_query: bool
    is_redundant: bool
    truncated: bool = False


class MetaQAKGEnv:
    """Fast in-memory bidirectional MetaQA knowledge graph environment."""

    def __init__(self, kb_path: str | Path) -> None:
        self.kb_path = Path(kb_path)
        self.adj: dict[str, list[tuple[tuple[str, str, str], str, int]]] = defaultdict(list)
        self.norm_to_entities: dict[str, list[str]] = defaultdict(list)
        self.all_relations: set[str] = set()
        self._load_graph(self.kb_path)

    def _load_graph(self, path: Path) -> None:
        triples: set[tuple[str, str, str]] = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = tuple(line.split("|", 2))
            if len(parts) != 3:
                continue
            triples.add(parts)

        seen_entities: set[str] = set()
        for triple in sorted(triples):
            s, r, o = triple
            self.adj[s].append((triple, o, 1))
            self.adj[o].append((triple, s, -1))
            self.all_relations.add(r)
            for ent in (s, o):
                if ent not in seen_entities:
                    seen_entities.add(ent)
                    self.norm_to_entities[norm(ent)].append(ent)

    def resolve_entities(self, query_entity: str) -> list[str]:
        """Resolve an entity string via exact match first, then normalized lookup."""
        q = query_entity.strip().strip("[]\"'")
        if not q:
            return []
        if q in self.adj:
            return [q]
        return list(self.norm_to_entities.get(norm(q), []))

    @staticmethod
    def format_facts(facts: Iterable[tuple[str, str, str]]) -> str:
        """Format triples identically to `metaqa_pilot_v2.evidence`."""
        return "\n".join(f"{s} | {r.replace('_', ' ')} | {o}" for s, r, o in sorted(set(facts)))

    def parse_search_query(self, raw_query: str) -> tuple[str, str | None]:
        """Parse `Entity | relation` or `Entity` inside `<search>...</search>`."""
        q = raw_query.strip()
        if "|" in q:
            ent, rel = q.split("|", 1)
            return ent.strip(), canonicalize_relation(rel)
        return q, None

    def search(
        self,
        raw_query: str,
        seen_queries: set[tuple[str, str | None]] | None = None,
        max_facts: int = 40,
    ) -> SearchStepResult:
        """Execute one `<search>` action against the in-memory MetaQA KG."""
        entity_raw, rel = self.parse_search_query(raw_query)
        query_sig = (norm(entity_raw), rel)
        is_redundant = bool(seen_queries is not None and query_sig in seen_queries)
        if seen_queries is not None:
            seen_queries.add(query_sig)

        matched_entities = self.resolve_entities(entity_raw)
        if not matched_entities:
            return SearchStepResult(
                raw_query=raw_query,
                entity=entity_raw,
                relation=rel,
                facts=[],
                observation_text=(
                    f"<observation>No entity found for '{entity_raw}'. "
                    "Check exact spelling from the question or prior observations.</observation>"
                ),
                valid_query=False,
                is_redundant=is_redundant,
            )

        collected: list[tuple[str, str, str]] = []
        seen_triples: set[tuple[str, str, str]] = set()
        for ent in matched_entities:
            for triple, _nbr, _dir in self.adj.get(ent, []):
                if rel is not None and triple[1] != rel:
                    continue
                if triple not in seen_triples:
                    seen_triples.add(triple)
                    collected.append(triple)

        collected.sort()
        truncated = len(collected) > max_facts
        kept = collected[:max_facts]

        if not kept:
            rel_hint = f" with relation '{rel}'" if rel else ""
            obs = f"<observation>No triples found for '{entity_raw}'{rel_hint}.</observation>"
            return SearchStepResult(
                raw_query=raw_query,
                entity=entity_raw,
                relation=rel,
                facts=[],
                observation_text=obs,
                valid_query=False,
                is_redundant=is_redundant,
            )

        body = self.format_facts(kept)
        if truncated:
            body += f"\n... ({len(collected) - max_facts} more triples omitted; filter by relation to narrow down)"
        return SearchStepResult(
            raw_query=raw_query,
            entity=entity_raw,
            relation=rel,
            facts=kept,
            observation_text=f"<observation>\n{body}\n</observation>",
            valid_query=True,
            is_redundant=is_redundant,
            truncated=truncated,
        )


def support_paths_2hop(
    facts: Iterable[tuple[str, str, str]],
    topic: str,
    relation: str,
    gold: Iterable[str],
) -> dict[str, set[frozenset[tuple[str, str, str]]]]:
    """Verify which gold answers have a complete 2-hop support chain in `facts`.

    Adapted directly from `prepare_metaqa_link_probe.py` with normalized matching
    so it can serve as a Grounding / Process Reward verifier in multi-turn RL.
    """
    topic_n = norm(topic)
    gold_n = {norm(g) for g in gold if g.strip()}
    fact_list = list(facts)
    mids = {norm(o): o for s, r, o in fact_list if norm(s) == topic_n and r == relation}
    paths: dict[str, set[frozenset[tuple[str, str, str]]]] = defaultdict(set)
    for s, r, o in fact_list:
        s_n, o_n = norm(s), norm(o)
        if r == relation and o_n in mids and s_n in gold_n and s_n != topic_n:
            first_hop = next(
                (t for t in fact_list if norm(t[0]) == topic_n and t[1] == relation and norm(t[2]) == o_n),
                None,
            )
            if first_hop is not None:
                paths[s_n].add(frozenset((first_hop, (s, r, o))))
    return dict(paths)


def load_metaqa_questions(
    qa_path: str | Path,
    only_same_role_2hop: bool = False,
    max_samples: int | None = None,
    seed: int = 42,
) -> list[MetaQAExample]:
    """Load MetaQA `qa_*.txt` (`question\\tgold1|gold2|...`)."""
    examples: list[MetaQAExample] = []
    for idx, line in enumerate(Path(qa_path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or "\t" not in line:
            continue
        q, gold_raw = line.split("\t", 1)
        gold = [g.strip() for g in gold_raw.split("|") if g.strip()]
        m_role = TWO_HOP_SAME_ROLE_RE.fullmatch(q.strip())
        role = m_role.group(1).lower() if m_role else None
        if only_same_role_2hop and role is None:
            continue
        m_topic = TOPIC_RE.search(q)
        topic = m_topic.group(1).strip() if m_topic else ""
        examples.append(MetaQAExample(qid=idx, question=q.strip(), topic=topic, gold=gold, role=role))

    if max_samples is not None and len(examples) > max_samples:
        rng = random.Random(seed)
        examples = rng.sample(examples, max_samples)
    return examples


SYSTEM_PROMPT = (
    "You are a precise knowledge-graph reasoning agent.\n"
    "You do NOT have the knowledge graph memorized. To answer multi-hop questions accurately, "
    "you MUST query the local knowledge graph using:\n"
    "  <search>Entity | relation</search>\n"
    "or\n"
    "  <search>Entity</search>\n"
    "Common relations: directed_by, starred_actors, written_by, has_genre, release_year, in_language.\n"
    "After each <search>...</search>, the environment returns matching triples in <observation>...</observation>.\n"
    "Important:\n"
    "1. Think step-by-step inside <think>...</think>.\n"
    "2. If multiple entities (e.g. ALL directors or ALL actors of a movie) match the question condition, "
    "query ALL relevant entities and take the union of valid answers (excluding the topic movie itself).\n"
    "3. Once you have sufficient evidence, stop searching and output ONLY a JSON array of answer strings inside "
    "<answer>[\"Answer 1\", \"Answer 2\"]</answer>."
)


def build_initial_messages(question: str, token_budget: int | None = None) -> list[dict[str, str]]:
    user_content = f"Question: {question}"
    if token_budget is not None:
        user_content += (
            f"\nThinking budget target: keep your total generated reasoning under {token_budget} tokens "
            "while remaining accurate."
        )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
