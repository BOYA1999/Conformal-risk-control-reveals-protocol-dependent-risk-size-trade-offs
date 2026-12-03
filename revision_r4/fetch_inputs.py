import argparse,hashlib,json,zipfile
from pathlib import Path
import requests
P=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description='Fetch pinned upstream inputs and verify SHA256; no data are stored in git.')
parser.add_argument('--verify-only',action='store_true')
parser.add_argument('--scope',choices=['primary','bxaic','m7','all'],default='primary')
a=parser.parse_args()
rows=json.loads((P/'provenance/input_sources.json').read_text(encoding='utf8'))
rows=[r for r in rows if a.scope=='all' or r['relative_path'].startswith({'primary':'inputs/','bxaic':'inputs/bxaic/','m7':'m7/'}.get(a.scope,''))]
for r in rows:
 f=P/r['relative_path']
 if not f.exists() and not a.verify_only:
  f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_suffix(f.suffix+'.download')
  with requests.get(r['url'],stream=True,timeout=60) as src,tmp.open('wb') as dst:
   src.raise_for_status()
   for data in src.iter_content(1024*1024):dst.write(data)
  with tmp.open('rb') as src:actual=hashlib.file_digest(src,'sha256').hexdigest()
  assert actual==r['sha256'],f'Unexpected download hash: {r["relative_path"]}'
  tmp.replace(f)
 assert f.exists(),f'Missing {r["relative_path"]}; run fetch_inputs.py --scope {a.scope} or supply the exact pinned asset.'
 with f.open('rb') as src:actual=hashlib.file_digest(src,'sha256').hexdigest()
 assert actual==r['sha256'],f'Unexpected input hash: {r["relative_path"]}'
 print('verified',r['relative_path'],flush=True)
 if f.suffix=='.zip' and not a.verify_only:
  with zipfile.ZipFile(f) as z:
   root=(P/'m7/upstream').resolve()
   for name in z.namelist():assert (root/name).resolve().is_relative_to(root)
   z.extractall(root)
print(f'Verified {len(rows)} assets for scope={a.scope}.')
