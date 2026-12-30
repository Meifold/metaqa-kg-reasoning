"""Local CPU smoke test for MetaQA KG environment, Verifier, and multi-turn masking."""

from pathlib import Path

from kg_env import MetaQAKGEnv, load_metaqa_questions
from verifier import score_trajectory


def main() -> None:
    sample_dir = Path(__file__).parent / "sample_metaqa"
    env = MetaQAKGEnv(sample_dir / "kb.txt")
    questions = load_metaqa_questions(sample_dir / "qa_sample.txt", only_same_role_2hop=True)
    assert len(questions) == 2, f"Expected 2 sample questions, got {len(questions)}"

    # --- Test 1: K-9 exact 2-hop multi-turn search trajectory ---
    q1 = questions[0]
    seen = set()
    retrieved = set()

    s1 = env.search("k-9 | director", seen_queries=seen)  # test case-insensitive & alias resolution
    assert s1.valid_query and not s1.is_redundant
    retrieved.update(s1.facts)

    s2 = env.search("Rod Daniel | directed_by", seen_queries=seen)
    assert s2.valid_query and len(s2.facts) == 4
    retrieved.update(s2.facts)

    good_traj = (
        "<think>Find director of K-9.</think><search>k-9 | director</search>\n"
        f"{s1.observation_text}\n"
        "<think>Find all films by Rod Daniel.</think><search>Rod Daniel | directed_by</search>\n"
        f"{s2.observation_text}\n"
        '<think>Exclude K-9 itself.</think><answer>["Home Alone 4", "Teen Wolf", "Beethoven\'s 2nd"]</answer>'
    )
    r_good = score_trajectory(
        good_traj,
        q1.gold,
        retrieved,
        topic=q1.topic,
        role=q1.role,
        generated_tokens=180,
        token_budget=512,
        length_penalty_weight=0.15,
    )
    assert r_good.exact and r_good.f1 == 1.0 and r_good.support_recall == 1.0
    print("[PASS] Test 1 (K-9 exact 2-hop trajectory):", r_good.to_dict())

    # --- Test 2: Over-budget & partial answer (D625-style single-actor omission) ---
    q2 = questions[1]
    seen2, ret2 = set(), set()
    a1 = env.search("Around the World in 80 Days | starred_actors", seen_queries=seen2)
    ret2.update(a1.facts)
    a2 = env.search("Jackie Chan | starred_actors", seen_queries=seen2)
    ret2.update(a2.facts)
    a_dup = env.search("Jackie Chan | actor", seen_queries=seen2)  # redundant alias search
    assert a_dup.is_redundant

    partial_traj = (
        '<think>Only checked Jackie Chan, missed Cécile de France.</think>'
        '<answer>["Rush Hour", "Shanghai Noon"]</answer>'
    )
    r_partial = score_trajectory(
        partial_traj,
        q2.gold,
        ret2,
        topic=q2.topic,
        role=q2.role,
        n_redundant_searches=1,
        generated_tokens=768,
        token_budget=512,
        length_penalty_weight=0.15,
    )
    assert not r_partial.exact and r_partial.f1 == 0.8 and r_partial.length_penalty > 0
    assert r_good.total_reward > r_partial.total_reward
    print("[PASS] Test 2 (Partial + redundant + over-budget penalty):", r_partial.to_dict())
    print("\nAll local smoke tests passed!")


if __name__ == "__main__":
    main()
