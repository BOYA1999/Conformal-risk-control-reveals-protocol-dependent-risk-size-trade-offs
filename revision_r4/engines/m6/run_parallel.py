import argparse,json,subprocess,sys,time
from pathlib import Path
R=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--benchmark',action='store_true');parser.add_argument('--run-all',action='store_true');args=parser.parse_args()
assert args.benchmark != args.run_all
start=time.perf_counter();processes=[];handles=[]
expected=json.loads((R/'outputs/expected_grid.json').read_text(encoding='utf-8'))['cells']
for worker in [0,1]:
    cmd=[sys.executable,str(R/'run_worker.py'),'--worker',str(worker)]
    if args.benchmark:cmd+=['--benchmark'];name=f'concurrent_replay_{worker}'
    else:
        queue=R/'outputs'/f'queue_{worker}.json';queue.write_text(json.dumps(expected[worker::2],indent=2),encoding='utf-8')
        cmd+=['--queue',str(queue)];name=f'training_worker_{worker}'
    handle=(R/'outputs'/f'{name}.log').open('w',encoding='utf-8');handles.append(handle)
    processes.append(subprocess.Popen(cmd,stdout=handle,stderr=subprocess.STDOUT))
if args.run_all:
    baseline_count=len(list((R/'cells').glob('*.json')))
    while any(process.poll() is None for process in processes):
        finished=len(list((R/'cells').glob('*.json')));elapsed=time.perf_counter()-start
        progress={'phase':'training_and_scoring','expected_cells':210,'completed_cells':finished,'remaining_cells':210-finished,'workers':2,'elapsed_run_seconds':elapsed,'rolling_remaining_seconds':(210-finished)*elapsed/(finished-baseline_count) if finished>baseline_count else None,'estimate_limit':'rolling estimate uses completed task mix only; later task/architecture stopping times may differ'}
        temp=R/'outputs/progress.tmp';temp.write_text(json.dumps(progress,indent=2),encoding='utf-8');temp.replace(R/'outputs/progress.json')
        time.sleep(10)
returncodes=[process.wait() for process in processes]
for handle in handles:handle.close()
assert returncodes==[0,0],returncodes
if args.benchmark:
    results=[json.loads((R/'outputs'/f'concurrent_replay_{i}.json').read_text(encoding='utf-8')) for i in [0,1]]
    assert all(x['status']=='PASS' for x in results)
    baseline=json.loads((R/'outputs/pilot_estimate.json').read_text(encoding='utf-8'))['actual_total_seconds']*2
    wall=time.perf_counter()-start
    result={'status':'PASS','concurrent_pair_wall_seconds_including_process_start':wall,'isolated_pair_reference_seconds_excluding_process_start':baseline,'conservative_speedup':baseline/wall,'per_worker_seconds':[x['total_seconds'] for x in results],'same_seed_tensor_and_full_scores_exact':True,'decision_rule':'use two workers if conservative_speedup>=1.15; otherwise retain sequential entry'}
    (R/'outputs/concurrency_benchmark.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)
else:
    records=[json.loads((R/'cells'/f'{x["cell_id"]}.json').read_text(encoding='utf-8')) for x in expected]
    assert len(records)==210 and all(x['status']=='complete' for x in records)
    result={'status':'complete','expected_cells':210,'completed_cell_records':len(records),'run_wall_seconds':time.perf_counter()-start,'workers':2,'scope':'five B-XAIC splits, seven tasks, two architectures, three seeds; fresh training and full cal/test four-method scores; original frozen manuscript weights preserved'}
    (R/'outputs/training_grid_completed.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)

