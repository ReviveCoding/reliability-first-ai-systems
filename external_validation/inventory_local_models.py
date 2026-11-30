from pathlib import Path
import json
root=Path("/mnt/e/Project11/03_Models")
files=[{"relative_path":str(p.relative_to(root)),"bytes":p.stat().st_size}
       for p in sorted(root.rglob("*")) if p.is_file() and (p.suffix in {".gguf",".safetensors"} or p.name.startswith("pytorch_model"))]
info={"scope":str(root),"metadata_only":True,"weights_read_or_downloaded":False,
      "root_directories":[p.name for p in sorted(root.iterdir()) if p.is_dir()],
      "base_model_directories":[p.name for p in sorted((root/"base").iterdir()) if p.is_dir()],
      "model_files":files,
      "stronger_tool_capable_model_verified":False,
      "global_absence_claimed":False}
target=Path(__file__).resolve().parent/"local_model_inventory.json"
target.write_text(json.dumps(info,indent=2)+"\n")
print(json.dumps(info,indent=2))
