from pathlib import Path
import gzip,hashlib,csv,json,shutil
root=Path(__file__).resolve().parent
source=Path("/mnt/e/Project11/01_Projects/Reliability-First-AI-Systems/verification/external_readiness_20261130/bdd100k_candidate_pool.csv")
destination=root/"readiness"/"bdd100k_candidate_pool.csv.gz"
with source.open("rb") as inp, destination.open("wb") as raw:
    with gzip.GzipFile(filename="",mode="wb",compresslevel=9,fileobj=raw,mtime=0) as out:
        shutil.copyfileobj(inp,out)
with gzip.open(destination,"rb") as f:
    restored=f.read()
expected="1982823fa1aceced09ad4e326ceb4f8f69a14cec632899fcbdc84f3d747a1c96"
assert hashlib.sha256(restored).hexdigest()==expected
rows=list(csv.DictReader(restored.decode("utf-8-sig").splitlines()))
info={"archive":str(destination.relative_to(root)),"archive_bytes":destination.stat().st_size,
      "archive_sha256":hashlib.sha256(destination.read_bytes()).hexdigest(),
      "restored_bytes":len(restored),"restored_sha256":expected,"rows":len(rows),
      "columns":list(rows[0]),"purpose":"Metadata-only candidate inventory; no assigned calibration/final split and no proof of untouched status."}
(root/"readiness"/"candidate_pool_archive.json").write_text(json.dumps(info,indent=2)+"\n")
print(json.dumps(info,indent=2))
print(json.dumps({"first_row":rows[0]},indent=2))
