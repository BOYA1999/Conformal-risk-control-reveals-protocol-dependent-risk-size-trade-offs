import csv, hashlib, importlib.metadata as md, json, platform, re, sys
from pathlib import Path
R=Path(__file__).resolve().parent
E=R/'paper_evidence'
E.mkdir(parents=True,exist_ok=True)
U=R/'upstream/pharmaco-explainer-f40599677e52574b86d8e7ccc6dc842471519cbd'
keys=['python','torch','torch-geometric','rdkit','numpy','pandas','scikit-learn','scipy','pyarrow']
actual={k:(platform.python_version() if k=='python' else md.version(k)) for k in keys}
exports={}
for name in ['x86','aarch64']:
 p=U/'envs'/f'{name}.yaml'
 versions={}
 for line in p.read_text().splitlines():
  match=re.match(r'\s*-\s*([A-Za-z0-9_-]+)(==|=)([^=\s]+)',line)
  if match and match[1] in keys: versions[match[1]]=match[3]
 exports[name]={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'versions':versions}
rows=[{'package':k,'upstream_x86':exports['x86']['versions'].get(k,''),'upstream_aarch64':exports['aarch64']['versions'].get(k,''),'actual_runtime':actual[k],'matches_x86':actual[k]==exports['x86']['versions'].get(k)} for k in keys]
with (E/'environment_comparison.csv').open('w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
result={'status':'runtime_versions_recorded_against_pinned_exports','pinned_commit':'f40599677e52574b86d8e7ccc6dc842471519cbd','exports':exports,'actual':{'executable':sys.executable,'platform':platform.platform(),'python':sys.version,'packages':actual},'scope':'Fresh runtime inspection only. The earlier WSL inventory is a dated historical record, not repeated by this script. No package installation or environment change is performed by this entry. Exact checkpoint-to-export mapping is not established.'}
(E/'environment_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(result,ensure_ascii=False,indent=2))
