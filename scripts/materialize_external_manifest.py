"""Reference the existing 100-image COCO external set without copying it."""
import json
from pathlib import Path
from src.evaluation.natural_robustness import content_hash
from src.evaluation.natural_robustness_config import ORIGINAL_ROOT
from scripts.prepare_natural_robustness_manifest import validate
ROOT=Path(ORIGINAL_ROOT); SOURCE=ROOT/"data/coco_external"; OUT=Path("artifacts/natural_robustness/external_coco_retrospective.json")
def main():
    selected=json.loads((SOURCE/"selected_annotations.json").read_text()); rows=[]
    for r in selected:
        path=SOURCE/"images"/r["file_name"]; truths=[]
        for o in r["objects"]:
            x,y,w,h=o["bbox"]; truths.append({"class_id":15 if o["category_id"]==17 else 16,"bbox":[x,y,x+w,y+h]})
        rows.append({"image_id":str(r["image_id"]),"path":str(path),"source_group":f"coco2017:{r['image_id']}","split":"pilot","retrospective":True,"conditions":[],"content_sha256":content_hash(path),"truths":truths,"annotations_frozen":True})
    validate(rows); OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps({"schema":"natural-robustness-v1","status":"retrospective_not_held_out","source":str(SOURCE),"rows":rows},indent=2)); print(OUT)
if __name__=='__main__': main()
