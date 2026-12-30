"""MetaQA prototype. Usage: python metaqa_pilot.py DATA_DIR [--run]"""
import argparse, json, random, re, time, hashlib
from collections import defaultdict
from pathlib import Path

def norm(s):
    return ' '.join(s.casefold().split())

def read_questions(path, n, seed):
    buckets = defaultdict(list)
    for i, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        q, gold = line.split('\t', 1)
        match = re.fullmatch(r'which (?:movies|films) (?:share|have) the same (director|actor) of \[([^\]]+)\]\s*\??', q, re.I)
        if match:
            role, topic = match.groups()
            buckets[role.lower()].append((i, q, topic, role.lower(), gold.split('|')))
    rng = random.Random(seed)
    return [item for role in ('director','actor') for item in rng.sample(buckets[role], n//2)]

def load_graph(path):
    idx = defaultdict(list)
    for f in sorted(set(tuple(x.split('|', 2)) for x in path.read_text(encoding='utf-8').splitlines() if x.strip())):
        if len(f)!=3:
            continue
        s,r,o=f
        idx[s].append((f,o,1))
        idx[o].append((f,s,-1))
    return idx

def candidates(idx, topic, role):
    rel={'director':'directed_by','actor':'starred_actors'}[role]
    pool, paths = set(), defaultdict(list)
    for a, mid, d1 in idx.get(topic,[]):
        pool.add(a)
        for b, end, d2 in idx[mid]:
            pool.add(b)
            if a[1]==b[1]==rel and d1==1 and d2==-1 and end!=topic:
                paths[norm(end)].append(frozenset((a,b)))
    chains=sorted({tuple(sorted(c)) for alternatives in paths.values() for c in alternatives})
    return pool, chains, paths, rel

def evidence(facts):
    return '\n'.join(f'{s} | {r.replace("_"," ")} | {o}' for s,r,o in sorted(facts))

def pick(pool, chains, mode, topic, rel, count, budget):
    scoped={f for c in chains for f in c}
    units = chains if mode=='chain' else [(f,) for f in sorted(scoped if mode=='ablation' else pool)]
    selected=set()
    base={f: int(f[1]==rel)+int(topic in (f[0],f[2])) for f in pool}
    sizes={f:max(1,count(evidence([f])+'\n')) for f in pool}
    nodes={topic}
    covered=False
    while True:
        options=[]
        for unit in units:
            new=set(unit)-selected
            if not new: continue
            if mode=='connected' and not any(nodes.intersection((f[0],f[2])) for f in new): continue
            gain=sum(base[f] for f in new)
            if mode=='connected':
                gain+=0.25 + 0.5*int(not covered and any(f[1]==rel for f in new))
            if gain>0:
                options.append((-gain/sum(sizes[f] for f in new),unit,new))
        for _,unit,new in sorted(options,key=lambda x:(x[0],x[1])):
            if count(evidence(selected|new))<=budget:
                selected.update(new)
                nodes.update(x for f in new for x in (f[0],f[2]))
                covered |= any(f[1]==rel for f in new)
                break
        else:
            return selected

def run(data, out, run_model, budget=256, model_id='Qwen/Qwen2.5-1.5B-Instruct', revision=None, model_path=None):
    out.mkdir(parents=True,exist_ok=True)
    idx=load_graph(data/'kb.txt')
    splits={'dev':read_questions(data/'qa_dev.txt',10,20261110),
            'test':read_questions(data/'qa_test.txt',60,20261111)}
    config=dict(model=model_id,budget=budget,model_run=run_model,
                sha256={f:hashlib.sha256((data/f).read_bytes()).hexdigest()
                        for f in ('kb.txt','qa_dev.txt','qa_test.txt')}, samples=splits)
    (out/'manifest.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    modes=('fact','connected','chain','ablation')
    if run_model:
        import torch, transformers
        from transformers import AutoTokenizer,AutoModelForCausalLM
        device='cuda' if torch.cuda.is_available() else 'cpu'
        minicpm=model_id.casefold()=='openbmb/minicpm5-2b'
        lfm=model_id.casefold()=='liquidai/lfm3-1.7b'
        if lfm and (not revision or not re.fullmatch(r'[a-f0-9]{40}', revision)):
            raise ValueError('LFM3 requires a pinned official model revision.')
        source=str(model_path.resolve()) if model_path else model_id
        opts={'revision':None if model_path else revision,'trust_remote_code':lfm,'local_files_only':bool(model_path)}
        print('Loading',model_id,revision or '', 'on',device,flush=True)
        tok=AutoTokenizer.from_pretrained(source,**opts)
        dtype=(torch.bfloat16 if minicpm or lfm else torch.float16) if device=='cuda' else torch.float32
        model=AutoModelForCausalLM.from_pretrained(source,torch_dtype=dtype,**opts).to(device).eval()
        print('Model loaded:',device,flush=True)
        config.update(device=device,dtype=str(dtype),thinking=minicpm,max_new_tokens=1024 if minicpm else 384,torch=torch.__version__,transformers=transformers.__version__,revision=revision or getattr(model.config,'_commit_hash',None))
        (out/'manifest.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
        count=lambda x: len(tok.encode(x,add_special_tokens=False))
    rows=[]
    for split,samples in splits.items():
        if split=='test' and run_model:
            dev_summary={mode: dict(
                parsed=sum(r['parsed'] for r in rows if r['mode']==mode),
                correct=sum(r['em'] for r in rows if r['mode']==mode),
                mean_generation_s=sum(r['generation_s'] for r in rows if r['mode']==mode)/len(splits['dev']))
                for mode in modes}
            (out/'dev_summary.json').write_text(json.dumps(dev_summary,indent=2),encoding='utf-8')
            print('Dev checks:',dev_summary,flush=True)
            if lfm and not any(r['parsed'] for r in rows):
                raise RuntimeError('No valid outputs in the development check; review before testing.')
        for j,(i,q,topic,role,gold) in enumerate(samples):
            gold={norm(x) for x in gold}
            start=time.perf_counter()
            pool,chains,paths,rel=candidates(idx,topic,role)
            retrieval=time.perf_counter()-start
            coverage=gold & paths.keys()
            if not run_model:
                rows.append(dict(split=split,id=i,role=role,covered=len(coverage),gold=len(gold),chains=len(chains)))
                continue
            order=list(modes)
            random.Random(301+i).shuffle(order)
            for mode in order:
                start=time.perf_counter()
                selected=pick(pool,chains,mode,topic,rel,count,budget)
                context=evidence(selected)
                selection=time.perf_counter()-start
                supported={a for a in coverage if any(c<=selected for c in paths[a])}
                prompt=f'Use only the evidence. Return movie titles only; never return actor or director names, intermediate entities, or explanations. Find the person linked to the movie in the question, then list the other movies linked to that same person by the requested relation. Return one flat JSON array of double-quoted movie titles, for example [\"Example Movie One\", \"Example Movie Two\"]. If there are no supported titles, return [].\nEvidence:\n{context}\nQuestion: {q.replace("[","").replace("]","")}'
                start=time.perf_counter()
                messages=[dict(role='user',content=prompt)]
                template_opts={'enable_thinking':minicpm} if (minicpm or lfm) else {}
                batch=tok.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt',**template_opts).to(device)
                with torch.inference_mode():
                    seq=model.generate(**batch,do_sample=False,max_new_tokens=1024 if minicpm else 384,pad_token_id=tok.eos_token_id)
                inp=batch['input_ids'].shape[-1]
                raw=tok.decode(seq[0][inp:],skip_special_tokens=True)
                answer_text=raw
                if minicpm:
                    end_id=tok.get_vocab().get('</think>')
                    continuation=seq[0][inp:].tolist()
                    if end_id is not None and end_id in continuation:
                        answer_text=tok.decode(continuation[continuation.index(end_id)+1:],skip_special_tokens=True)
                    elif '</think>' in raw:
                        answer_text=raw.split('</think>',1)[1]
                generation=time.perf_counter()-start
                try:
                    parsed=json.loads(answer_text.strip())
                    if not isinstance(parsed,list) or not all(isinstance(a,str) for a in parsed): raise ValueError()
                    answers={norm(a) for a in parsed if a.strip()}
                    valid=True
                except (ValueError,TypeError):
                    answers=set()
                    valid=False
                rows.append(dict(split=split,id=i,mode=mode,role=role,q=q,gold=sorted(gold),
                    candidate_supported=sorted(coverage),selected_supported=sorted(supported),
                    selected=sorted(selected),raw=raw,answer_text=answer_text,parsed=valid,predicted=sorted(answers),
                    em=valid and answers==gold,f1=2*len(answers&gold)/(len(answers)+len(gold)),
                    evidence_tokens=count(context),input_tokens=inp,output_tokens=len(seq[0])-inp,
                    candidate_s=retrieval,selection_s=selection,generation_s=generation))
            with (out/'predictions.jsonl').open('a',encoding='utf-8') as log:
                for row in rows[-len(modes):]: log.write(json.dumps(row,ensure_ascii=False)+'\n')
            if j%5==0: print(split,j+1,'/',len(samples),flush=True)
    if not run_model:
        for split in splits:
            part=[r for r in rows if r['split']==split]
            print(split,len(part),'questions;',sum(r['covered'] for r in part),'of',sum(r['gold'] for r in part),'gold answers have a matched two-hop path')
        return
    test=[r for r in rows if r['split']=='test']
    summary={}
    for mode in modes:
        part=[r for r in test if r['mode']==mode]
        summary[mode]=dict(n=len(part),correct=sum(r['em'] for r in part),
            mean_f1=sum(r['f1'] for r in part)/len(part),
            candidate_coverage=sum(len(r['candidate_supported']) for r in part)/sum(len(r['gold']) for r in part),
            support_recall=sum(len(r['selected_supported']) for r in part)/sum(len(r['gold']) for r in part),
            mean_input_tokens=sum(r['input_tokens'] for r in part)/len(part),
            mean_pipeline_s=sum(r['candidate_s']+r['selection_s']+r['generation_s'] for r in part)/len(part),
            invalid=sum(not r['parsed'] for r in part))
    pair={m:{r['id']:r for r in test if r['mode']==m} for m in modes}
    for mode in ('fact','connected','ablation'):
        before,after=pair[mode],pair['chain']
        repaired=[i for i in before if not before[i]['em'] and after[i]['em']]
        summary[f'chain_vs_{mode}']=dict(baseline_wrong=sum(not r['em'] for r in before.values()),
            repaired=repaired, repaired_with_restored_support=[i for i in repaired
                if set(after[i]['selected_supported'])-set(before[i]['selected_supported'])],
            regressions=[i for i in before if before[i]['em'] and not after[i]['em']])
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--out',type=Path,default=Path('metaqa_pilot_output'))
    p.add_argument('--run',action='store_true')
    p.add_argument('--budget',type=int,default=256)
    p.add_argument('--model',default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--revision')
    p.add_argument('--model-path',type=Path)
    a=p.parse_args()
    if a.run and (a.out/'predictions.jsonl').exists():
        p.error('Choose a fresh --out directory to avoid mixing runs.')
    run(a.data,a.out,a.run,a.budget,a.model,a.revision,a.model_path)
