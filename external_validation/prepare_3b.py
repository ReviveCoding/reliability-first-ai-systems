from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parent
p=json.loads((root/"provenance.json").read_text())
model=Path("/mnt/e/Project11/03_Models/gguf/G1/qwen2.5-3b-instruct-q4_k_m.gguf")
h=hashlib.sha256()
with model.open("rb") as f:
    for block in iter(lambda:f.read(8*1024*1024),b""):
        h.update(block)
p["model"]={"path":str(model),"filename":model.name,"size_bytes":model.stat().st_size,"sha256":h.hexdigest(),
            "base_model":"https://huggingface.co/Qwen/Qwen2.5-3B-Instruct",
            "gguf_origin_status":"Preexisting local file; exact hash verified, quantization supplier not yet verified."}
(root/"provenance_3b.json").write_text(json.dumps(p,indent=2)+"\n")
print(json.dumps(p["model"],indent=2))
