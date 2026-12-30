import hashlib
import random
import re
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metaqa_formal import BUDGETS, MODEL, REV, norm, read, save
from metaqa_pilot_v2 import candidates, evidence, load_graph, pick
from tokenizers import Tokenizer

out = Path('metaqa_uncapped_followup/selection_expansion')
out.mkdir(exist_ok=True)
data = Path.cwd().parents[2] / 'Downloads'
formal = read(Path('metaqa_formal_plan.json'))
for name in ('kb.txt', 'qa_test.txt'):
    assert hashlib.sha256((data / name).read_bytes()).hexdigest() == formal['data_sha'][name]
tokenizer = Path('.metaqa_runtime/lfm3_pinned/tokenizer.json')
assert hashlib.sha256(tokenizer.read_bytes()).hexdigest() == formal['tokenizer_sha']
tk = Tokenizer.from_file(str(tokenizer))


def count(value):
    return len(tk.encode(value, add_special_tokens=False).ids)


seed = 20261114
used = {j['id'] for j in formal['jobs'] if j['shard'] != 'smoke'}
for file in Path('.').glob('metaqa*/manifest.json'):
    sample = read(file).get('samples', {})
    if isinstance(sample, dict):
        used.update(row[0] for row in sample.get('test', []) if isinstance(row, list))
samples = defaultdict(list)
seen = set()
test = list(enumerate((data / 'qa_test.txt').read_text(encoding='utf-8').splitlines(), 1))
random.Random(seed).shuffle(test)
for i, line in test:
    q, gold = line.split('\t', 1)
    match = re.fullmatch(r'which (?:movies|films) (?:share|have) the same (director|actor) of \[([^\]]+)\]\s*\??', q, re.I)
    if not match:
        continue
    role, topic = match.groups()
    role = role.lower()
    label = (norm(topic), role)
    if i in used or label in seen:
        continue
    seen.add(label)
    samples[role].append((i, q, topic, role, gold.split('|')))
print('Eligible unique topics:', {role: len(items) for role, items in samples.items()}, flush=True)
samples = {role: items[:500] for role, items in samples.items()}
assert samples.get('actor') and samples.get('director')
save(out / 'sample.json', dict(samples=samples, seed=seed))
graph = load_graph(data / 'kb.txt')
rows = []
generation_candidates = defaultdict(list)
started = time.perf_counter()
for sample in samples.values():
    for i, q, topic, role, gold in sample:
        gold = set(map(norm, gold))
        begin = time.perf_counter()
        pool, chains, paths, rel = candidates(graph, topic, role)
        retrieval_s = time.perf_counter() - begin
        coverage = sorted(gold & paths.keys())
        for budget in BUDGETS:
            pair = []
            for mode in ('chain', 'ablation'):
                begin = time.perf_counter()
                selected = pick(pool, chains, mode, topic, rel, count, budget)
                context = evidence(selected)
                tokens = count(context)
                selection_s = time.perf_counter() - begin
                assert tokens <= budget
                support = sorted(a for a in coverage if any(path <= selected for path in paths[a]))
                pair.append(dict(key=f'expansion-{i}-{budget}-{mode}', id=i, q=q, role=role,
                                 budget=budget, mode=mode, format='triples', gold=sorted(gold),
                                 facts=sorted(selected), evidence=context, evidence_tokens=tokens,
                                 supported=support, candidate_supported=coverage,
                                 candidate_s=retrieval_s, selection_s=selection_s,
                                 prior=dict(dtype='torch.bfloat16', device='paired experiment',
                                            prefix_sha='', f1=None, exact=None)))
            rows.extend(pair)
            if pair[0]['supported'] != pair[1]['supported']:
                generation_candidates[budget, role].append(pair)
assert len(rows) == 6 * sum(map(len, samples.values()))
save(out / 'screening.json', dict(rows=rows, seconds=time.perf_counter()-started))
rng = random.Random(seed)
assignments = {'local': [], 'cloud': []}
jobs = []
for (budget, role), pairs in sorted(generation_candidates.items()):
    rng.shuffle(pairs)
    # Balance which method uniquely supports an answer where both directions occur.
    groups = defaultdict(list)
    for pair in pairs:
        c, a = (set(j['supported']) for j in pair)
        groups[bool(c-a), bool(a-c)].append(pair)
    chosen = []
    while len(chosen) < 5 and any(groups.values()):
        for direction in sorted(groups):
            if groups[direction] and len(chosen) < 5:
                chosen.append(groups[direction].pop())
    for pair in chosen:
        worker = min(assignments, key=lambda name: len(assignments[name]))
        assignments[worker].extend(j['key'] for j in pair)
        jobs.extend(pair)
assert jobs and len(jobs) <= 60
manifest = dict(model=MODEL, revision=REV, plan_sha=hashlib.sha256((out/'screening.json').read_bytes()).hexdigest(),
                jobs=jobs, assignments=assignments)
save(out / 'manifest.json', manifest)
cloud_keys = set(assignments['cloud'])
save(out / 'cloud_manifest.json', dict(manifest, assignments={'cloud': assignments['cloud']},
                                     jobs=[j for j in jobs if j['key'] in cloud_keys]))
with zipfile.ZipFile(out / 'selection_expansion_cloud.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    for name in ('metaqa_formal.py', 'metaqa_uncapped.py'):
        archive.write(name, name)
    archive.write(out / 'cloud_manifest.json', 'manifest.json')
print('SCREENING_DONE', len(rows), 'GENERATION', {k:len(v) for k,v in assignments.items()}, flush=True)
