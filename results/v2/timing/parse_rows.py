"""Turn the ROW/COST/ENV lines printed by notebook 6 into a session JSON."""
import json, sys
src, dst = sys.argv[1], sys.argv[2]
out = {'cpu': {}, 'gpu': {}, 'cost': {}}
for line in open(src):
    p = line.split()
    if not p: continue
    if p[0] == 'ROW':
        out[p[1]][p[2].replace('_', ' ')] = dict(zip(['median_ms', 'q1_ms', 'q3_ms', 'mean_ms', 'std_ms'], map(float, p[3:8])))
    elif p[0] == 'COST':
        out['cost'][p[1].replace('_', ' ')] = {'params_M': float(p[2]), 'GMACs': float(p[3])}
    elif p[0] == 'ENV':
        k = ['session_id', 'utc_time', 'cpu', 'logical_cpus', 'gpu', 'torch', 'torchvision', 'numpy', 'python', 'git_commit']
        out['env'] = dict(zip(k, [s.replace('_', ' ') if i in (2, 4) else s for i, s in enumerate(p[1:])]))
        out['env'].update(cpu_threads_used=4, warmup=10, timed_runs=200, rounds=4, input=[1, 3, 256, 256], precision='float32')
out['gpu'] = out['gpu'] or None
json.dump(out, open(dst, 'w'), indent=1)
print(dst)
