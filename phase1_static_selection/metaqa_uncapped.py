"""Rerun only the 138 formal MetaQA outputs stopped by the generation cap."""
import argparse
import hashlib
import json
import os
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from metaqa_formal import MODEL, REV, CAP, norm, read, save

PLAN = Path('metaqa_formal_plan.json')
ROOT = Path('metaqa_uncapped_followup')
ARCHIVE = Path('metaqa_formal_780_archive.zip')


def prepare():
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    jobs = {j['key']: j for j in read(PLAN)['jobs'] if j['shard'] != 'smoke'}
    source = {}
    for folder, pattern in [('metaqa_formal_local','local-*.json'),
                            ('metaqa_formal_cloud_resume_local','cloud-*.json'),
                            ('metaqa_formal_cloud_checkpoints','cloud-*.json')]:
        for f in Path(folder).glob(pattern):
            if f.stem in source:
                assert source[f.stem].read_bytes() == f.read_bytes()
            else:
                source[f.stem] = f
    assert source.keys() == jobs.keys() and len(source) == 780
    all_rows = {k: read(f) for k,f in source.items()}
    assert all(r['key'] == k and r['plan_sha'] == plan_sha for k,r in all_rows.items())
    capped = [k for k in jobs if all_rows[k]['reached_cap']]
    assert len(capped) == 138
    local = [k for k in capped if '4060' in all_rows[k]['device']][:69]
    cloud = [k for k in capped if k not in set(local)]
    assert len(local) == len(cloud) == 69
    assignments = {'local': local, 'cloud': cloud, 'cloud_a': cloud[::2], 'cloud_b': cloud[1::2]}
    manifest = dict(plan_sha=plan_sha,model=MODEL,revision=REV,assignments=assignments,jobs=[])
    for k in capped:
        old=all_rows[k]
        assert old['total_tokens']==CAP and len(old['output_ids'])==CAP
        manifest['jobs'].append(dict(jobs[k],prior={a:old[a] for a in (
            'device','dtype','torch','transformers','output_ids','correct','extra','missing','f1',
            'exact','json_valid','ended_thinking','generation_s')}))
    ROOT.mkdir(exist_ok=True)
    save(ROOT/'manifest.json',manifest)
    with zipfile.ZipFile(ARCHIVE,'x',zipfile.ZIP_DEFLATED) as z:
        for f in (PLAN,Path('metaqa_formal_verified_summary.json'),Path('metaqa_formal_verified_per_question.jsonl')):
            z.write(f,f.name)
        for k,f in source.items():
            z.write(f,'records/'+k+'.json')
    with zipfile.ZipFile(ARCHIVE) as z:
        assert z.testzip() is None and len(z.namelist())==783
    for worker in ('cloud','cloud_a','cloud_b'):
        keys=set(assignments[worker])
        bundle={**manifest,'assignments':{worker:assignments[worker]},
                'jobs':[j for j in manifest['jobs'] if j['key'] in keys]}
        save(ROOT/f'{worker}.json',bundle)
        with zipfile.ZipFile(ROOT/f'{worker}.zip','w',zipfile.ZIP_DEFLATED) as z:
            z.write('metaqa_uncapped.py')
            z.write('metaqa_formal.py')
            z.write(ROOT/f'{worker}.json','manifest.json')
    print('Verified archive: 780 formal rows; follow-up: 138; local 69, cloud 69 (35+34 if split).')


def run(manifest_path, worker, out, model_path):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
    target = os.environ.get('METAQA_DEVICE', 'cuda')
    assert target in ('cpu', 'cuda') and (target == 'cpu' or torch.cuda.is_available()), 'Requested device unavailable.'
    m=read(manifest_path)
    assert (m['model'],m['revision'])==(MODEL,REV)
    lookup={j['key']:j for j in m['jobs']}
    selected=[lookup[k] for k in m['assignments'][worker]]
    out.mkdir(parents=True,exist_ok=True)
    device=torch.cuda.get_device_name() if target == 'cuda' else 'Colab CPU'
    source=str(model_path.resolve()) if model_path else MODEL
    opts=dict(trust_remote_code=True,local_files_only=bool(model_path))
    if not model_path: opts['revision']=REV
    tok=AutoTokenizer.from_pretrained(source,**opts)
    close=tok.encode('</think>',add_special_tokens=False)
    assert close
    todo=defaultdict(list)
    for j in selected:
        p=out/(j['key']+'.json')
        if p.exists():
            r=read(p); assert r['key']==j['key'] and r['plan_sha']==m['plan_sha'] and r['generation_cap'] is None
        else: todo[j['prior']['dtype']].append(j)
    print('Device:',device,'assigned',len(selected),'missing',sum(map(len,todo.values())),flush=True)
    deadline = float(os.environ.get('METAQA_DEADLINE_UNIX', 'inf'))
    class Progress(StoppingCriteria):
        def __init__(self,key,n):
            self.key=key; self.n=n
        def __call__(self,input_ids,scores,**kwargs):
            produced=input_ids.shape[1]-self.n
            if produced%512==0:
                print('PROGRESS',self.key,produced,flush=True)
            return time.time() >= deadline
    for original_dtype, jobs in todo.items():
        dtype={'torch.bfloat16':torch.bfloat16,'torch.float16':torch.float16}[original_dtype]
        model=AutoModelForCausalLM.from_pretrained(source,dtype=dtype,**opts).to(target).eval()
        context_limit=model.config.max_position_embeddings
        eos=model.generation_config.eos_token_id
        eos={eos} if isinstance(eos,int) else set(eos or [])
        for j in jobs:
            if time.time() >= deadline:
                print('DEADLINE before', j['key'], flush=True)
                return
            control_path = out.parent / 'control.json'
            if control_path.exists():
                control = read(control_path)
                if control.get('pause') or time.time() >= control.get('pause_after_unix', float('inf')):
                    save(out.parent / f'{worker}_paused.json', dict(worker=worker, next_key=j['key'],
                                                                  paused_at_unix=time.time()))
                    print('PAUSED before', j['key'], flush=True)
                    return
            k=j['key']; text=j['evidence']
            assert len(tok.encode(text,add_special_tokens=False))==j['evidence_tokens']
            q=j['q'].replace('[','').replace(']','')
            prompt=('Use only the evidence. Return movie titles only; never return actor or director names, '
                    'intermediate entities, or explanations. Find the person linked to the movie in the '
                    'question, then list the other movies linked to that same person by the requested relation. '
                    'Return one flat JSON array of double-quoted movie titles, for example '
                    '["Example Movie One", "Example Movie Two"]. If there are no supported titles, return [].'
                    f'\nEvidence:\n{text}\nQuestion: {q}')
            batch=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=True,
                add_generation_prompt=True,enable_thinking=True,return_dict=True,return_tensors='pt').to(target)
            assert tok.decode(batch['input_ids'][0],skip_special_tokens=False).rstrip().endswith('<think>')
            n=batch['input_ids'].shape[1]
            start=time.perf_counter()
            print('START',k,original_dtype,flush=True)
            with torch.inference_mode():
                ids=model.generate(**batch,do_sample=False,max_length=context_limit,max_new_tokens=None,
                    pad_token_id=tok.eos_token_id,stopping_criteria=StoppingCriteriaList([Progress(k,n)]))[0][n:].tolist()
            elapsed=time.perf_counter()-start
            marker=next((i for i in range(len(ids)) if ids[i:i+len(close)]==close),None)
            ended=bool(ids and ids[-1] in eos)
            if not ended and time.time() >= deadline:
                print('DEADLINE during', k, len(ids), 'tokens', flush=True)
                return
            final_ids=ids[marker+len(close):len(ids)-int(ended)] if marker is not None else []
            final=tok.decode(final_ids,skip_special_tokens=True).strip()
            pred=set()
            try:
                ans=json.loads(final)
                if not isinstance(ans,list) or not all(isinstance(a,str) for a in ans): raise ValueError()
                pred={norm(a) for a in ans if a.strip()}; valid=True
            except ValueError:
                valid=False
            g=set(j['gold']); tp=len(g&pred); old=j['prior']
            if 'output_ids' in old:
                prefix=next((i for i,(a,b) in enumerate(zip(ids,old['output_ids'])) if a!=b),min(len(ids),CAP))
                same_prefix=prefix==CAP
            else:
                prefix=None
                same_prefix=len(ids)>=CAP and hashlib.sha256(json.dumps(ids[:CAP],separators=(',',':')).encode()).hexdigest()==old['prefix_sha']
            save(out/(k+'.json'),dict(key=k,id=j['id'],mode=j['mode'],budget=j['budget'],format=j['format'],
                gold=sorted(g),supported=j['supported'],plan_sha=m['plan_sha'],worker=worker,device=device,dtype=str(dtype),
                original_device=old['device'],original_dtype=old['dtype'],model=MODEL,revision=REV,
                torch=torch.__version__,transformers=transformers.__version__,generation_cap=None,
                context_limit=context_limit,input_tokens=n,total_tokens=len(ids),thinking_tokens=marker if marker is not None else len(ids)-int(ended),
                final_tokens=len(final_ids),ended_thinking=marker is not None,ended_naturally=ended,
                reached_context=n+len(ids)>=context_limit and not ended,first_7000_identical=same_prefix,
                common_prefix_tokens=prefix,json_valid=valid,predicted=sorted(pred),correct=tp,extra=len(pred-g),missing=len(g-pred),
                exact=valid and pred==g,f1=2*tp/(len(g)+len(pred)),prior_f1=old['f1'],prior_exact=old['exact'],
                generation_s=elapsed,raw=tok.decode(ids,skip_special_tokens=False),final=final,output_ids=ids))
            print('SAVED',k,len(ids),'tokens',round(elapsed,1),'s','EOS',ended,'JSON',valid,flush=True)
        del model
        if target == 'cuda':
            torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--manifest',type=Path,default=ROOT/'manifest.json')
    p.add_argument('--worker')
    p.add_argument('--out',type=Path)
    p.add_argument('--model-path',type=Path)
    a=p.parse_args()
    if a.prepare: prepare()
    else: run(a.manifest,a.worker,a.out,a.model_path)
