import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, quantiles

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metaqa_pilot_v2 import candidates, evidence, load_graph, norm
from tokenizers import Tokenizer


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


root = Path('metaqa_uncapped_followup/selection_expansion')
formal = read(Path('metaqa_formal_plan.json'))
kb = Path.cwd().parents[2] / 'Downloads' / 'kb.txt'
tokenizer_path = Path('.metaqa_runtime/lfm3_pinned/tokenizer.json')
assert sha(kb) == formal['data_sha']['kb.txt']
assert sha(tokenizer_path) == formal['tokenizer_sha']
screening_path = root / 'screening.json'
assert sha(screening_path) == read(root / 'manifest.json')['plan_sha']
tokenizer = Tokenizer.from_file(str(tokenizer_path))
graph = load_graph(kb)
frozen = defaultdict(dict)
for row in read(screening_path)['rows']:
    key = (row['id'], row['budget'])
    assert row['mode'] not in frozen[key]
    frozen[key][row['mode']] = row

questions = []
for sample in read(root / 'sample.json')['samples'].values():
    for qid, question, topic, role, answers in sample:
        gold = set(map(norm, answers))
        _, chains, paths, _ = candidates(graph, topic, role)
        assert chains and all(len(chain) == 2 for chain in chains)
        uses = Counter(fact for chain in chains for fact in chain)
        # Average additional chains sharing a fact, over all chain–fact occurrences.
        sharing = sum(n * (n-1) for n in uses.values()) / (2 * len(chains))
        full_tokens = len(tokenizer.encode(evidence(uses), add_special_tokens=False).ids)
        metrics = {}
        for budget in (128, 256, 512):
            pair = frozen[qid, budget]
            assert set(pair) == {'chain', 'ablation'}
            for row in pair.values():
                assert row['q'] == question and set(row['gold']) == gold
                assert set(row['candidate_supported']) == gold & paths.keys()
                selected = set(map(tuple, row['facts']))
                assert selected <= uses.keys()
                assert set(row['supported']) == {a for a in gold if any(p <= selected for p in paths.get(a, []))}
            chain, single = (set(pair[mode]['supported']) for mode in ('chain', 'ablation'))
            metrics[budget] = dict(chain=len(chain), single=len(single),
                                   chain_only=len(chain-single), single_only=len(single-chain))
        questions.append(dict(id=qid, role=role, gold=len(gold), sharing=sharing,
                              full_tokens=full_tokens, budgets=metrics))
assert len({q['id'] for q in questions}) == len(questions) == 782
assert len(frozen) == 3 * len(questions)

low, high = quantiles([q['sharing'] for q in questions], n=3, method='inclusive')
for q in questions:
    q['group'] = '低' if q['sharing'] <= low else '中' if q['sharing'] <= high else '高'

rng = random.Random(20261114)


def paired_delta(q, budget):
    row = q['budgets'][budget]
    return 100 * (row['chain'] - row['single']) / q['gold']


def resampled_means(values):
    return [mean(rng.choices(values, k=len(values))) for _ in range(4000)]


def interval(values):
    a, b = quantiles(values, n=40, method='inclusive')[0::38]
    return f'[{a:+.3f}, {b:+.3f}]'


lines = [
    '# MetaQA 候选链事实共享程度分层分析', '',
    '使用已冻结的 782 道题和 4,692 条筛选记录。从同一知识图谱重建候选链，并逐条核对完整支持答案集合。分析只使用证据筛选结果。',
    '共享程度按候选链中的事实出现次数计算。每次出现的事实贡献它还出现在哪几条其他候选链中，再对所有出现的位置取平均。分组只使用筛选前的候选链。',
    f'按全体题目的三分位数分组，分界为 {low:.3f} 和 {high:.3f}。相同分数归入同一组。支持率先按题计算，再对题取平均。区间为按题配对重采样的 95% 探索性区间。',
    '',
    '| 证据预算 | 共享程度 | 题数（演员／导演） | 整链支持率 | 逐条支持率 | 整链减逐条（百分点） | 95% 区间 | 整链胜／平／负 | 整链独有／逐条独有答案数 |',
    '|---:|---|---|---:|---:|---:|---|---|---|',
]
interactions = []
for budget in (128, 256, 512):
    draws = {}
    estimates = {}
    for group in ('低', '中', '高'):
        subset = [q for q in questions if q['group'] == group]
        values = [paired_delta(q, budget) for q in subset]
        draws[group] = resampled_means(values)
        estimates[group] = mean(values)
        roles = Counter(q['role'] for q in subset)
        rates = [100 * mean(q['budgets'][budget][m]/q['gold'] for q in subset) for m in ('chain', 'single')]
        outcomes = Counter((v > 0)-(v < 0) for v in values)
        exclusive = [sum(q['budgets'][budget][m] for q in subset) for m in ('chain_only', 'single_only')]
        lines.append(f'| {budget} | {group} | {len(subset)}（{roles["actor"]}／{roles["director"]}） | {rates[0]:.2f}% | {rates[1]:.2f}% | {estimates[group]:+.3f} | {interval(draws[group])} | {outcomes[1]}／{outcomes[0]}／{outcomes[-1]} | {exclusive[0]}／{exclusive[1]} |')
    gap = estimates['高'] - estimates['低']
    ci = interval([a-b for a, b in zip(draws['高'], draws['低'])])
    interactions.append(f'- {budget} token 档，高共享组相对低共享组的整链优势变化为 {gap:+.3f} 个百分点，95% 区间 {ci}。')

lines += ['', *interactions, '',
          '预算压力用全候选事实的证据 token 除以该档预算表示。比例至多 1 表示全候选事实可以装入，比例大于 2 表示预算小于全候选事实长度的一半。',
          '', '| 预算 | 预算压力 | 题数 | 整链减逐条（百分点） | 95% 区间 |',
          '|---:|---|---:|---:|---|']
for budget in (128, 256, 512):
    groups = defaultdict(list)
    for q in questions:
        ratio = q['full_tokens']/budget
        groups[0 if ratio <= 1 else 1 if ratio <= 2 else 2].append(paired_delta(q, budget))
    for index, label in enumerate(('≤1', '1–2（含 2）', '>2')):
        values = groups[index]
        if values:
            lines.append(f'| {budget} | {label} | {len(values)} | {mean(values):+.3f} | {interval(resampled_means(values))} |')

lines += ['', '高低共享组也可能同时在题型、候选事实长度和标准答案数量上有所不同。分层结果用于描述这些样本中的差异。']
(root / '链共享程度分层报告.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
(root / 'chain_sharing_by_question.json').write_text(json.dumps(questions, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
