"""Audit paired native/custom full-model timings without counting TP replicas twice."""
import argparse
import json
from pathlib import Path
import statistics


def describe(values):
    x=sorted(values)
    def pct(p):
        pos=(len(x)-1)*p;i=int(pos);a=pos-i
        return x[i]*(1-a)+x[min(i+1,len(x)-1)]*a
    return dict(median=statistics.median(x),p10=pct(.1),p90=pct(.9),minimum=min(x),maximum=max(x),n=len(x))


def analyze(root):
    matrix=[('scan-native','native'),('scan-custom','custom'),
            ('reverse-custom','custom'),('reverse-native','native')]
    jobs={};versions=None;options=None;hashes=None
    for name,backend in matrix:
        ranks=[json.loads((root/name/f'rank{r}.json').read_text()) for r in range(4)]
        for rank,row in enumerate(ranks):
            assert row['status']=='completed',(name,rank,row['status'])
            assert row['comparison_backend']==backend
            assert not row['quantization'] and not row['communication_compute_pipeline']
            assert len(row['samples'])==35
            assert all(s['fullgraph_replays']==31 for s in row['samples'])
            env=row['environment']
            actual=(env['torch'],env['cuda'],env['nccl'],env['versions'])
            if versions is None:versions=actual
            assert actual==versions,'software changed'
            if options is None:options=env['options']
            assert env['options']==options,'model/scheduler/graph options changed'
            if hashes is None:hashes=(env['source_sha256'],row['experimental_source_sha256'])
            assert (env['source_sha256'],row['experimental_source_sha256'])==hashes,'source changed'
            assert env['options']['quantization'] is None
            for proof in row['backend_proof']:
                assert proof['selected_backend']==backend and len(proof['inventory'])==48
                assert proof['captured_token_counts']==[1,2,4,8,16,32,64]
                assert proof['quantization'] is False and proof['communication_compute_pipeline'] is False
            for sample in row['samples']:
                assert sample['max_rank']==ranks[0]['samples'][row['samples'].index(sample)]['max_rank']
        for a,b in [(0,1),(2,3)]:
            assert [s['output_sha256'] for s in ranks[a]['samples']]==[s['output_sha256'] for s in ranks[b]['samples']]
        jobs[name]=ranks
    cases=sorted({s['case'] for s in jobs['scan-native'][0]['samples']},key=lambda x:int(x.split('_')[1][1:]))
    rows=[];comparisons=[]
    for case in cases:
        values={}
        for backend in ['native','custom']:
            samples=[s for name,b in matrix if b==backend for s in jobs[name][0]['samples'] if s['case']==case]
            assert len(samples)==10
            values[backend]={key:describe([s['max_rank'][key] for s in samples]) for key in ['e2e_ms','decode_step_ms','prefill_batch_ms']}
            values[backend]['tokens_per_second']=describe([s['generated_tokens_per_second'] for s in samples])
            for rank in [0,2]:
                recorded=[s['output_sha256'] for name,b in matrix if b==backend for s in jobs[name][rank]['samples'] if s['case']==case]
                assert len(set(recorded))==1,('within-backend restart nondeterminism',backend,case,rank)
        native,custom=values['native'],values['custom']
        row=dict(case=case,batch_per_dp=int(case.split('_')[1][1:]),**values,
                 e2e_latency_reduction_pct=(1-custom['e2e_ms']['median']/native['e2e_ms']['median'])*100,
                 decode_latency_reduction_pct=(1-custom['decode_step_ms']['median']/native['decode_step_ms']['median'])*100,
                 throughput_speedup=native['e2e_ms']['median']/custom['e2e_ms']['median'])
        row['per_process']={name:{key:statistics.median([s['max_rank'][key] for s in jobs[name][0]['samples'] if s['case']==case]) for key in ['e2e_ms','decode_step_ms']} for name,b in matrix}
        rows.append(row)
        for rank in [0,2]:
            a=next(s for s in jobs['scan-native'][rank]['samples'] if s['case']==case)
            b=next(s for s in jobs['scan-custom'][rank]['samples'] if s['case']==case)
            assert a['input_sha256']==b['input_sha256']
            comparisons.append(dict(case=case,dp_rank=rank//2,all_generated_tokens_equal=a['token_ids']==b['token_ids'],
                                    equal_positions=sum(x==y for xs,ys in zip(a['token_ids'],b['token_ids'],strict=True) for x,y in zip(xs,ys,strict=True)),
                                    compared_positions=sum(len(x) for x in a['token_ids'])))
    return dict(status='audited',scope='full real 48-layer Qwen3-30B-A3B BF16, CUDA Graph; not a DeepEP comparison',
                rank_reductions='per-repetition MAX across four ranks; retain rank0 copy, do not multiply samples by TP',
                independent_processes_per_backend=2,samples_per_cell=10,rows=rows,
                best_e2e_case=max(rows,key=lambda r:r['e2e_latency_reduction_pct'])['case'],
                generated_token_comparisons=comparisons,environment=dict(torch=versions[0],cuda=versions[1],nccl=versions[2],versions=versions[3]),
                options=options,benchmark_source_sha256=jobs['scan-native'][0]['benchmark_source_sha256'])


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=analyze(a.root);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    for row in result['rows']:
        print(row['case'],'native',round(row['native']['e2e_ms']['median'],2),'custom',round(row['custom']['e2e_ms']['median'],2),'E2E reduction',round(row['e2e_latency_reduction_pct'],2),'decode reduction',round(row['decode_latency_reduction_pct'],2))
    print('best',result['best_e2e_case'])
    print('generated sequence exact',sum(x['all_generated_tokens_equal'] for x in result['generated_token_comparisons']),'/',len(result['generated_token_comparisons']))


if __name__=='__main__':main()
