"""Freeze MetaQA evidence once, then run independent resumable GPU shards."""
import argparse
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

MODEL = 'LiquidAI/LFM3-1.7B'
REV = '1da06bec6a819da10b54c67e5c90972b46d81871'
CAP = 7000
MODES = ('fact', 'connected', 'chain', 'ablation')
BUDGETS = (128, 256, 512)

def norm(x):
    return ' '.join(x.casefold().split())

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def save(p, obj):
    tmp = p.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)

def prepare(data, tokenizer, dest):
    from tokenizers import Tokenizer
    from metaqa_pilot_v2 import candidates, evidence, load_graph, pick, read_questions
    tk = Tokenizer.from_file(str(tokenizer))
    count = lambda x: len(tk.encode(x, add_special_tokens=False).ids)
    graph = load_graph(data/'kb.txt')
    old = read(Path('metaqa_lfm3_direct_output/manifest.json'))
    used = {r[0] for r in old['samples']['test']}
    used_topics = {norm(r[2]) for split in old['samples'].values() for r in split}
    candidates_test = read_questions(data/'qa_test.txt', 400, 20261110)
    samples = {}
    for role in ('director','actor'):
        topics = set(used_topics)
        samples[role] = []
        for r in candidates_test:
            if r[3] != role or r[0] in used or norm(r[2]) in topics:
                continue
            topics.add(norm(r[2]))
            samples[role].append(r)
            if len(samples[role]) == 30: break
        assert len(samples[role]) == 30
    smoke = next(r for r in old['samples']['dev'] if r[0] == 9717)
    jobs = []
    def add(r, shard):
        i,q,topic,role,gold = r
        gold = set(map(norm,gold))
        start = time.perf_counter()
        pool,chains,paths,rel = candidates(graph,topic,role)
        candidate_s = time.perf_counter()-start
        grid = [(256,'chain')] if shard=='smoke' else [(b,m) for b in BUDGETS for m in MODES]
        random.Random(20261110+i).shuffle(grid)
        for b,m in grid:
            start = time.perf_counter()
            facts = pick(pool,chains,m,topic,rel,count,b)
            text = evidence(facts)
            n = count(text)
            selection_s = time.perf_counter()-start
            assert n <= b
            supported = sorted(a for a in gold if any(c<=facts for c in paths.get(a,[])))
            j = dict(key=f'{shard}-{i}-{b}-{m}', shard=shard, id=i, role=role, q=q,
                     gold=sorted(gold), budget=b, mode=m, evidence=text, evidence_tokens=n,
                     facts=sorted(facts), candidate_supported=sorted(gold & paths.keys()),
                     supported=supported,candidate_s=candidate_s,selection_s=selection_s,format='triples')
            jobs.append(j)
            if shard!='smoke' and (b,m)==(512,'chain'):
                groups=defaultdict(list)
                for film,relation,person in sorted(facts):
                    assert relation in ('directed_by','starred_actors')
                    groups[relation,person].append(film)
                grouped='\n'.join(f'Films {"directed by" if rel=="directed_by" else "featuring"} {person}: {json.dumps(titles,ensure_ascii=False)}'
                                  for (rel,person),titles in sorted(groups.items()))
                jobs.append(dict(j,key=j['key']+'-grouped',evidence=grouped,
                                 evidence_tokens=count(grouped),format='grouped'))
    add(smoke,'smoke')
    for rs in samples.values():
        for i,r in enumerate(rs):
            add(r,'local' if i%2==0 else 'cloud')
    assert len(jobs)==781 and len({j['key'] for j in jobs})==781
    save(dest,dict(model=MODEL,revision=REV,cap=CAP,jobs=jobs,
                   tokenizer_sha=hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
                   data_sha={n:hashlib.sha256((data/n).read_bytes()).hexdigest() for n in ('kb.txt','qa_test.txt','qa_dev.txt')}))
    print('Frozen plan:',len(jobs),'jobs, 30 questions per GPU',flush=True)

def run(plan_path, out, shard, model_path, smoke_only, question_ids=None):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    plan=read(plan_path)
    assert (plan['model'],plan['revision'],plan['cap']) == (MODEL,REV,CAP)
    assert torch.cuda.is_available(), 'GPU required; CPU fallback is disabled.'
    out.mkdir(parents=True,exist_ok=True)
    plan_sha=hashlib.sha256(plan_path.read_bytes()).hexdigest()
    device=torch.cuda.get_device_name()
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    source=str(model_path.resolve()) if model_path else MODEL
    opts=dict(trust_remote_code=True,local_files_only=bool(model_path))
    if not model_path: opts['revision']=REV
    tok=AutoTokenizer.from_pretrained(source,**opts)
    model=AutoModelForCausalLM.from_pretrained(source,dtype=dtype,**opts).to('cuda').eval()
    close=tok.encode('</think>',add_special_tokens=False)
    assert close
    eos=model.generation_config.eos_token_id
    eos={eos} if isinstance(eos,int) else set(eos or [])
    print('Ready:',device,str(dtype),transformers.__version__,REV,'thinking=True cap=7000',flush=True)
    jobs=[j for j in plan['jobs'] if j['shard']=='smoke' or
          (not smoke_only and j['shard']==shard and (question_ids is None or j['id'] in question_ids))]
    if question_ids is not None:
        assert {j['id'] for j in jobs if j['shard']==shard}==question_ids
    for j in jobs:
        dest=out/(j['key']+'.json')
        if dest.exists():
            old=read(dest)
            assert old['plan_sha']==plan_sha and old['key']==j['key']
            continue
        text=j['evidence']
        assert len(tok.encode(text,add_special_tokens=False))==j['evidence_tokens']
        assert j['format']=='grouped' or j['evidence_tokens']<=j['budget']
        q=j['q'].replace('[','').replace(']','')
        prompt=('Use only the evidence. Return movie titles only; never return actor or director names, '
                'intermediate entities, or explanations. Find the person linked to the movie in the '
                'question, then list the other movies linked to that same person by the requested relation. '
                'Return one flat JSON array of double-quoted movie titles, for example '
                '["Example Movie One", "Example Movie Two"]. If there are no supported titles, return [].'
                f'\nEvidence:\n{text}\nQuestion: {q}')
        batch=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=True,
             add_generation_prompt=True,enable_thinking=True,return_dict=True,return_tensors='pt').to('cuda')
        assert tok.decode(batch['input_ids'][0],skip_special_tokens=False).rstrip().endswith('<think>')
        n=batch['input_ids'].shape[1]
        start=time.perf_counter()
        with torch.inference_mode():
            ids=model.generate(**batch,do_sample=False,max_new_tokens=CAP,pad_token_id=tok.eos_token_id)[0][n:].tolist()
        elapsed=time.perf_counter()-start
        marker=next((i for i in range(len(ids)) if ids[i:i+len(close)]==close),None)
        ended=bool(ids and ids[-1] in eos)
        final_ids=ids[marker+len(close):len(ids)-int(ended)] if marker is not None else []
        final=tok.decode(final_ids,skip_special_tokens=True).strip()
        pred=set()
        try:
            answer=json.loads(final)
            if not isinstance(answer,list) or not all(isinstance(a,str) for a in answer): raise ValueError()
            pred={norm(a) for a in answer if a.strip()}
            valid=True
        except ValueError:
            valid=False
        gold=set(j['gold'])
        tp=len(gold & pred)
        save(dest,dict(j,plan_sha=plan_sha,device=device,dtype=str(dtype),model=MODEL,revision=REV,
             torch=torch.__version__,transformers=transformers.__version__,generation_cap=CAP,
             input_tokens=n,total_tokens=len(ids),thinking_tokens=marker if marker is not None else len(ids)-int(ended),
             final_tokens=len(final_ids),ended_naturally=ended,ended_thinking=marker is not None,
             reached_cap=len(ids)==CAP and not ended,json_valid=valid,predicted=sorted(pred),correct=tp,
             extra=len(pred-gold),missing=len(gold-pred),precision=tp/len(pred) if pred else None,
             recall=tp/len(gold),f1=2*tp/(len(pred)+len(gold)),exact=valid and pred==gold,
             generation_s=elapsed,raw=tok.decode(ids,skip_special_tokens=False),final=final,output_ids=ids))
        print(j['key'],'saved',len(ids),'tokens',round(elapsed,1),'s','JSON',valid,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--plan',type=Path,default=Path('metaqa_formal_plan.json'))
    p.add_argument('--prepare',type=Path)
    p.add_argument('--tokenizer',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--shard',choices=('local','cloud'),default='local')
    p.add_argument('--model-path',type=Path)
    p.add_argument('--smoke-only',action='store_true')
    p.add_argument('--question-ids',type=int,nargs='+')
    a=p.parse_args()
    if a.prepare:
        prepare(a.prepare,a.tokenizer,a.plan)
    else:
        run(a.plan,a.out,a.shard,a.model_path,a.smoke_only,
            set(a.question_ids) if a.question_ids is not None else None)
