import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metaqa_formal import MODEL, REV, norm, read, save
from metaqa_pilot_v2 import evidence
from tokenizers import Tokenizer


root = Path('metaqa_uncapped_followup')
out = root / 'link_probe'
out.mkdir(exist_ok=True)
plan = hashlib.sha256(Path('metaqa_formal_plan.json').read_bytes()).hexdigest()
rows = {r['key']: r for r in map(json.loads, (root / 'merged_780.jsonl').open(encoding='utf-8'))}
for file in (root / 'table2_local_recheck/results').glob('*.json'):
    result = read(file)
    assert result['plan_sha'] == plan
    rows[result['key']].update(result)
groups = defaultdict(dict)
for row in rows.values():
    if row['mode'] in ('chain', 'ablation') and row['format'] == 'triples':
        groups[row['id'], row['budget']][row['mode']] = row
assert len(groups) == 180
tokenizer = Tokenizer.from_file('.metaqa_runtime/lfm3_pinned/tokenizer.json')


def count(facts):
    return len(tokenizer.encode(evidence(facts), add_special_tokens=False).ids)


def support_paths(facts, topic, relation, gold):
    directors_or_actors = {o for s, r, o in facts if s == topic and r == relation}
    paths = defaultdict(set)
    for s, r, o in facts:
        if r == relation and o in directors_or_actors and norm(s) in gold:
            paths[norm(s)].add(frozenset(((topic, r, o), (s, r, o))))
    return paths


audit = []
eligible = []
for (qid, budget), group in sorted(groups.items()):
    chain, ablation = group['chain'], group['ablation']
    if chain['facts'] == ablation['facts']:
        continue
    topic = chain['q'].split('[', 1)[1].split(']', 1)[0]
    relation = {'director': 'directed_by', 'actor': 'starred_actors'}[chain['role']]
    gold = set(chain['gold'])
    facts = {mode: set(map(tuple, row['facts'])) for mode, row in group.items()}
    paths = {mode: support_paths(f, topic, relation, gold) for mode, f in facts.items()}
    entry = dict(id=qid, budget=budget, question=chain['q'], directions=[])
    for donor_mode, base_mode in (('chain', 'ablation'), ('ablation', 'chain')):
        donor, base = group[donor_mode], group[base_mode]
        base_facts = facts[base_mode]
        donor_paths, base_paths = paths[donor_mode], paths[base_mode]
        assert set(donor_paths) == set(donor['supported'])
        assert set(base_paths) == set(base['supported'])
        extra = set(donor_paths) - set(base_paths)
        entry['directions'].append(dict(
            donor=donor_mode, base=base_mode, extra_supported=sorted(extra),
            donor_hit=sorted(extra & set(donor['predicted'])),
            base_hit=sorted(extra & set(base['predicted'])),
            donor_f1=donor['f1'], base_f1=base['f1']))
        for target in sorted(extra):
            for path in sorted(donor_paths[target], key=lambda p: tuple(sorted(p))):
                missing = path - base_facts
                if len(missing) != 1:
                    continue
                added = next(iter(missing))
                for removed in sorted(base_facts - path):
                    shared = base_facts - {removed}
                    changed = shared | {added}
                    repair_paths = set(support_paths(changed, topic, relation, gold))
                    shared_paths = set(support_paths(shared, topic, relation, gold))
                    if repair_paths != shared_paths | {target}:
                        continue
                    tokens = count(changed)
                    if tokens > budget:
                        continue
                    # Use the same remaining facts on both sides. Replace the removed
                    # line with a matched fact that cannot restore a gold answer.
                    controls = [removed]
                    for other in rows.values():
                        if other['id'] == qid and other['format'] == 'triples':
                            controls.extend(map(tuple, other['facts']))
                    for control in sorted(set(controls) - shared - {added}):
                        baseline = shared | {control}
                        if set(support_paths(baseline, topic, relation, gold)) != shared_paths:
                            continue
                        baseline_tokens = count(baseline)
                        delta = abs(tokens - baseline_tokens)
                        if baseline_tokens > budget or delta > 4:
                            continue
                        eligible.append(dict(id=qid, budget=budget, donor=donor_mode,
                                             base=base_mode, target=target, removed=removed,
                                             control=control, added=added,
                                             baseline_facts=sorted(baseline),
                                             baseline_tokens=baseline_tokens,
                                             baseline_supported=sorted(shared_paths),
                                             facts=sorted(changed), evidence_tokens=tokens, delta=delta,
                                             target_visible=any(norm(f[0]) == target for f in baseline)))
    audit.append(entry)
assert len(audit) == 20
save(out / 'audit_20_pairs.json', audit)
save(out / 'eligible_interventions.json', eligible)

# Start with a small balanced probe, using distinct questions when possible.
selected = []
used = set()
for donor in ('chain', 'ablation', 'chain', 'ablation'):
    candidates = [c for c in eligible if c['donor'] == donor and c['id'] not in used]
    if not candidates:
        continue
    case = min(candidates, key=lambda c: (not c['target_visible'], c['delta'],
                                         c['budget'], c['id'], c['target']))
    selected.append(case)
    used.add(case['id'])
assert selected, 'No eligible controlled replacements.'
save(out / 'selected_cases.json', selected)
jobs = []
for case in selected:
    base = groups[case['id'], case['budget']][case['base']]
    for kind in ('baseline', 'repair'):
        repair = kind == 'repair'
        job = {k: base[k] for k in ('id', 'mode', 'budget', 'format', 'q', 'gold', 'supported',
                                     'evidence', 'evidence_tokens', 'facts')}
        job['key'] = f"{base['key']}-{kind}"
        job['prior'] = dict(dtype='torch.bfloat16', device=base['device'], output_ids=base['output_ids'],
                            f1=base['f1'], exact=base['exact'])
        job.update(facts=case['baseline_facts'], evidence=evidence(case['baseline_facts']),
                   evidence_tokens=case['baseline_tokens'], supported=case['baseline_supported'])
        if repair:
            job.update(facts=case['facts'], evidence=evidence(case['facts']),
                       evidence_tokens=case['evidence_tokens'],
                       supported=sorted(set(case['baseline_supported']) | {case['target']}))
        jobs.append(job)
save(out / 'manifest.json', dict(plan_sha=plan, model=MODEL, revision=REV,
                                 jobs=jobs, assignments={'local': [j['key'] for j in jobs]}))
print('Audited pairs:', len(audit))
for donor in ('chain', 'ablation'):
    items = [d for a in audit for d in a['directions'] if d['donor'] == donor]
    print(donor, 'exclusive support', sum(len(d['extra_supported']) for d in items),
          'donor hits', sum(len(d['donor_hit']) for d in items),
          'base hits', sum(len(d['base_hit']) for d in items))
print('Eligible by direction:', Counter(c['donor'] for c in eligible))
for case in selected:
    print(case['id'], case['budget'], case['donor'], case['target'],
          case['delta'], case['target_visible'])
