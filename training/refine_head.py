"""Offline YOLO head refinement. Only aggregate validation counts leave memory."""
import csv, hashlib, json, math, random, tempfile
from pathlib import Path
import torch
from ultralytics import YOLO, settings
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evaluate import roc_auc_score, average_precision_score

if settings.get("sync"): settings.update({"sync":False})
torch.manual_seed(42)
rng=random.Random(42)
root=Path.home()/"nus_skin_work"
reports=Path(__file__).parent/"reports"
manifest=root/"private/split4_manifest.csv"
digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
assert digest==json.loads((reports/"split4_summary.json").read_text())["manifest_sha256"]
with manifest.open(encoding="utf8") as f:
    meta={r["image_id"]:r for r in csv.DictReader(f)}
base=root/"data/skin4_cls"
weights=root/"runs/skin4_robust_yolo26n_cls_s42_e30/weights/selected.pt"
model=YOLO(str(weights))
assert model.names=={0:"mel",1:"normal",2:"other"}
train=[]
for c,n in [("mel",1149),("normal",613),("other",2400)]:
    train+=rng.sample(sorted((base/"train"/c).glob("*.jpg")),n)
val=sorted((base/"val").rglob("*.jpg"))
assert len(val)==2949
for split,files in [("train",train),("val",val)]:
    assert all(meta[p.stem]["split"]==split and meta[p.stem]["label"]==p.parent.name for p in files)
assert not {meta[p.stem]["group"] for p in train}&{meta[p.stem]["group"] for p in val}
print("Verified split",len(train),len(val),flush=True)
features=[]
batches=[]

head=model.model.model[-1].linear
hook=head.register_forward_pre_hook(lambda m,args:features.append(args[0].detach().cpu()))
files=train+val
for i in range(0,len(files),32):
    features.clear()
    results=model.predict([str(p) for p in files[i:i+32]],imgsz=224,device=0,verbose=False)
    batch=features[-1]
    assert len(batch)==len(results)
    assert torch.allclose(head(batch.clone()).softmax(1),torch.stack([r.probs.data.cpu() for r in results]),atol=1e-5)
    batches.append(batch)
    if i%1600==0: print("Processed",i,flush=True)
hook.remove()
x=torch.cat(batches).float()
assert len(x)==len(files)
y=torch.tensor([list(model.names.values()).index(p.parent.name) for p in files])
layer=torch.nn.Linear(x.shape[1],3)
layer.load_state_dict(head.state_dict())
N=len(train)
def evaluate():
    s=layer(x[N:]).softmax(1)[:,0].detach()
    subsets={}
    for mod in ("clinical","dermoscopy"):
        idx=[i for i,p in enumerate(val) if meta[p.stem]["modality"]==mod and p.parent.name!="normal"]
        subsets[mod]=(s[idx],y[N:][idx]==0)
    t=min(float(a[b].sort(descending=True).values[math.ceil(.9*int(b.sum()))-1]) for a,b in subsets.values())
    out={"threshold":t,"normal_flags":int((s[y[N:]==1]>=t).sum())}
    for mod,(a,b) in subsets.items():
        out[mod]=dict(auc=roc_auc_score(b,a),ap=average_precision_score(b,a),tp=int((a[b]>=t).sum()),tn=int((a[~b]<t).sum()),positive=int(b.sum()),negative=int((~b).sum()))
    return out
result=dict(manifest=digest,checkpoint=hashlib.sha256(weights.read_bytes()).hexdigest(),seed=42,train=N,val=len(val),baseline=evaluate())
opt=torch.optim.AdamW(layer.parameters(),lr=.0003)
for epoch in range(5):
    for j in torch.randperm(N).split(128):
        loss=torch.nn.functional.cross_entropy(layer(x[j]),y[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
result["candidate"]=evaluate()
out=Path(tempfile.gettempdir())/"nus_skin4_head42.pt"
torch.save(layer.state_dict(),out)
result["head_sha256"]=hashlib.sha256(out.read_bytes()).hexdigest()
print(json.dumps(result,indent=2))
(reports/"head42_val.json").write_text(json.dumps(result,indent=2))



