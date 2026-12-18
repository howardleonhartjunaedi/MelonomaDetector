"""Paired offline validation. No test images, screen captures or identifiers exported."""
import csv, hashlib, json, random, sys
from pathlib import Path
import numpy as np
from PIL import Image
from ultralytics import YOLO, settings
sys.path.insert(0,str(Path(__file__).resolve().parent))
from screen_sim import screen_photo
from evaluate import roc_auc_score, threshold_for_sensitivity, wilson

if settings.get("sync"): settings.update({"sync":False})
root=Path.home()/"nus_skin_work"
reports=Path(__file__).parent/"reports"
manifest=root/"private/split4_manifest.csv"
digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
assert digest==json.loads((reports/"split4_summary.json").read_text())["manifest_sha256"]
with manifest.open(encoding="utf8") as f:
    meta={r["image_id"]:r for r in csv.DictReader(f) if r["split"] in ("train","val")}
out={"seed":42,"manifest":digest,"split":"val","simulation":"screen_sim.screen_photo","training_rows":{}}
groups={s:{r["group"] for r in meta.values() if r["split"]==s} for s in ("train","val")}
assert not groups["train"] & groups["val"]
for folder in ["skin4rob_cls","skin4scr_cls"]:
    fs=list((root/"data"/folder/"train").rglob("*.jpg"))
    ids=set()
    for p in fs:
        k=p.stem.split("__")[0]
        assert meta[k]["split"]=="train" and meta[k]["label"]==p.parent.name
        ids.add(k)
    out["training_rows"][folder]=[len(fs),len(ids),sum(meta[k]["label"]=="mel" for k in ids)]
print(out,flush=True)
val=sorted((root/"data/skin4_cls/val").rglob("*.jpg"))
assert len(val)==2949 and all(meta[p.stem]["label"]==p.parent.name and meta[p.stem]["split"]=="val" for p in val)
mods=np.array([meta[p.stem]["modality"] for p in val])
labels=np.array([p.parent.name for p in val])
modalities=["clinical","dermoscopy"]
rng=random.Random(42)
subset=list(np.where(labels=="mel")[0])
for m in modalities:
    subset+=rng.sample(list(np.where((labels=="other")&(mods==m))[0]),300)
def predict(model,items,sim=False):
    scores=[]
    noise=random.Random(42)
    for i in range(0,len(items),32):
        paths=items[i:i+32]
        images=[screen_photo(Image.open(p).convert("RGB"),noise) for p in paths] if sim else [str(p) for p in paths]
        results=model.predict(images,imgsz=224,device=0,verbose=False)
        scores.extend(float(r.probs.data[0]) for r in results)
    return np.array(scores)
for name,filename in [("skin4_robust","selected.pt"),("skin4screen","best.pt")]:
    w=root/"runs"/(name+"_yolo26n_cls_s42_e30")/"weights"/filename
    model=YOLO(str(w))
    assert model.names=={0:"mel",1:"normal",2:"other"}
    s=predict(model,val)
    t=json.loads((reports/"threshold_skin4_robust.json").read_text())["threshold"] if name=="skin4_robust" else min(threshold_for_sensitivity(labels[mods==m]=="mel",s[mods==m],.9) for m in modalities)
    result={"sha256":hashlib.sha256(w.read_bytes()).hexdigest(),"threshold":t,"normal_flags":int(sum(s[labels=="normal"]>=t))}
    def report(scores,ix):
        data={}
        for m in modalities:
            mask=(mods[ix]==m)&(labels[ix]!="normal")
            a=scores[mask]
            y=labels[ix][mask]=="mel"
            tp=int(sum(a[y]>=t)); n=int(sum(y))
            data[m]=dict(caught=tp,mel=n,ci95=wilson(tp,n),false_flags=int(sum(a[~y]>=t)),other=int(sum(~y)),auc=round(roc_auc_score(y,a),4))
        return data
    result["all_original"]=report(s,slice(None))
    result["paired_original"]=report(s[subset],subset)
    print(name,result,flush=True)
    sim=predict(model,[val[i] for i in subset],True)
    result["simulated"]=report(sim,subset)
    print(name,result["simulated"],flush=True)
    out[name]=result
    (reports/"capture_validation.json").write_text(json.dumps(out,indent=2))
