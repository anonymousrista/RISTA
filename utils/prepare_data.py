"""Obtain ML-100K from GroupLens and reconstruct the frozen 5-core LOO protocol."""
import argparse,hashlib,json,urllib.request,zipfile,io
from pathlib import Path
from utils.t2arec_protocol import create_split
ROOT=Path(__file__).resolve().parents[1]
URL='https://files.grouplens.org/datasets/movielens/ml-100k.zip'
EXPECTED='6eded7527f391125e4936e554e6695ee4280917988319d71110e1f4c75b37ffd'
def main():
 p=argparse.ArgumentParser();p.add_argument('--source-inter',type=Path);p.add_argument('--download',action='store_true');a=p.parse_args()
 if bool(a.source_inter)==a.download:p.error('Choose --source-inter FILE or --download')
 source=a.source_inter
 if a.download:
  data=ROOT/'data';data.mkdir(exist_ok=True)
  with urllib.request.urlopen(URL,timeout=90) as response:archive=zipfile.ZipFile(io.BytesIO(response.read()))
  (data/'MOVIELENS_README.txt').write_bytes(archive.read('ml-100k/README'))
  source=data/'ml-100k.inter';source.write_bytes(b'user_id:token\titem_id:token\trating:float\ttimestamp:float\n'+archive.read('ml-100k/u.data'))
 out=ROOT/'data'/'protocol';manifest=out/'manifest.json'
 if manifest.exists():
  m=json.loads(manifest.read_text());digest=hashlib.sha256((out/m['paths']['full']).read_bytes()).hexdigest()
  if digest!=EXPECTED:raise RuntimeError('Existing protocol does not match the paper')
  print('Existing protocol matches paper:',manifest);return
 manifest=create_split(source,out,'ml-100k',5,5);m=json.loads(manifest.read_text())
 if m['repaired_sha256']!=EXPECTED:raise RuntimeError('Protocol differs from frozen paper data; do not compare as exact reproduction')
 print(json.dumps({'manifest':str(manifest),'counts':m['count'],'sha256':m['repaired_sha256']},indent=2))
if __name__=='__main__':main()
