"""Does a fine-tuned Mirage still do what the published one does? A fixed 500-image subset of COCO val2017, default describe() call.

  python -I scripts/mirage_retention.py download --coco <new folder>
  python -I scripts/mirage_retention.py predict  --coco <folder> --name base --weights mirage.cact [--shard 0/2]
  python -I scripts/mirage_retention.py score    --coco <folder> base mirage_ft ...

score: every COCO box that is not a crowd counts. A box is found when a detection overlaps it at IoU 0.5 (one to one, higher score first);
"right name" also asks that the detection's name maps to the box's category: same word, plural, listed synonym, or a phrase that ends in one
("red traffic light", "woman in dress")."""
import argparse, collections, hashlib, io, json, os, random, re, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
URL = "https://s3.amazonaws.com/images.cocodataset.org/"
SYNONYMS = {  # comma separated; names on the left are COCO's. Written before any model was run.
    "person": "men,women,children,man,woman,boy,girl,child,kid,baby,people,player,skier,surfer,skateboarder,snowboarder,pedestrian,rider,lady,guy,adult,toddler,catcher,batter,umpire,chef,athlete,cyclist,spectator,human",
    "bicycle": "bike", "motorcycle": "motorbike,scooter,moped", "airplane": "plane,aeroplane,aircraft,jet,airliner", "car": "suv,sedan,taxi,cab,van,minivan,automobile,vehicle", "truck": "pickup,lorry",
    "bus": "minibus,coach", "train": "locomotive,tram", "boat": "ship,sailboat,canoe,kayak,yacht,ferry", "traffic light": "stoplight,traffic signal", "fire hydrant": "hydrant", "couch": "sofa,loveseat",
    "potted plant": "houseplant,plant", "dining table": "table,desk", "tv": "television,monitor,tv screen,computer monitor,computer screen", "cell phone": "phone,smartphone,cellphone,mobile phone", "remote": "remote control",
    "laptop": "laptop computer", "mouse": "computer mouse", "refrigerator": "fridge", "hair drier": "hairdryer,hair dryer", "teddy bear": "teddy,stuffed animal,stuffed bear,plush toy", "wine glass": "wineglass",
    "cup": "mug,glass,teacup", "donut": "doughnut", "cow": "cattle,bull,calf", "dog": "puppy", "cat": "kitten", "sheep": "lamb", "horse": "pony", "bird": "seagull,duck,pigeon,parrot,goose,gull",
    "handbag": "purse,bag", "suitcase": "luggage", "backpack": "rucksack", "tie": "necktie", "sports ball": "ball,tennis ball,soccer ball,baseball,basketball", "baseball glove": "glove,mitt", "baseball bat": "bat",
    "skis": "ski", "microwave": "microwave oven", "oven": "stove", "hot dog": "hotdog", "umbrella": "parasol", "tennis racket": "racket,racquet,tennis racquet"}


def download(a):
    (a.coco / "images").mkdir(parents=True, exist_ok=True); path = a.coco / "instances_val2017.json"
    if not path.exists():
        archive = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL + "annotations/annotations_trainval2017.zip", timeout=600).read()))
        path.write_bytes(archive.read("annotations/instances_val2017.json"))
    data = json.loads(path.read_text()); boxed = {x["image_id"] for x in data["annotations"] if not x["iscrowd"]}
    ids = sorted(random.Random(0).sample(sorted(boxed), a.count)); (a.coco / "subset.json").write_text(json.dumps(ids))
    def one(i):
        assert isinstance(i, int); f = a.coco / "images" / f"{i:012d}.jpg"
        if not f.exists():
            raw = urllib.request.urlopen(f"{URL}val2017/{i:012d}.jpg", timeout=60).read(); Image.open(io.BytesIO(raw)).verify(); f.write_bytes(raw)
    with ThreadPoolExecutor(8) as pool: list(pool.map(one, ids))
    print(len(ids), "images; subset hash", hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:12])


def predict(a):
    os.environ["CACTUS_TELEMETRY"] = "0"
    import cactus
    from cactus.agent import runtime
    runtime.set_threads(a.threads); vision = cactus.Mirage(weights=str(a.weights)); k, n = map(int, a.shard.split("/")); ids = json.loads((a.coco / "subset.json").read_text())[k::n]
    out = a.coco / f"{a.name}.{k}.jsonl"; done = {json.loads(l)["image_id"] for l in open(out)} if out.exists() else set()
    with open(out, "a") as f:
        for c, i in enumerate(x for x in ids if x not in done):
            rgb = np.asarray(Image.open(a.coco / "images" / f"{i:012d}.jpg").convert("RGB")); t = time.time(); r = vision.describe(rgb)
            for o in r.get("objects") or []: o.pop("mask", None)
            f.write(json.dumps({"image_id": i, "seconds": round(time.time() - t, 2), "result": r}, ensure_ascii=False) + "\n"); f.flush()
            if c % 50 == 0: print(c, flush=True)
    print("done", flush=True)


def lookup(categories):
    words = {c: c for c in categories}
    for c, others in SYNONYMS.items():
        for w in others.split(","): words.setdefault(w, c)
    return words


def category(name, words):
    tokens = re.sub(r"[^a-z ]", " ", re.split(r" (?:in|on|with|of|at|and|holding|wearing) ", str(name).lower())[0]).split()
    for start in range(len(tokens)):  # longest ending first: "red traffic light" -> "traffic light"
        tail = " ".join(tokens[start:])
        for w in (tail, tail[:-1] if tail.endswith("s") else tail, tail[:-2] if tail.endswith("es") else tail):
            if w in words: return words[w]
    return None


def overlap(a, b):
    lo, hi = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:]); inter = np.prod(np.clip(hi - lo, 0, None), -1); area = lambda z: np.prod(z[:, 2:] - z[:, :2], -1)
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def matched(iou, allowed):
    """Greedy one to one, detections in score order; iou [detections, truths]."""
    free, hits = np.ones(iou.shape[1], bool), 0
    for d in range(len(iou)):
        value = np.where(free & allowed[d], iou[d], 0)
        if len(value) and value.max() >= .5: free[value.argmax()] = False; hits += 1
    return hits


def load(coco, name):
    return {r["image_id"]: r for f in sorted(coco.glob(f"{name}.*.jsonl")) for r in map(json.loads, open(f))}


def score(a):
    data = json.loads((a.coco / "instances_val2017.json").read_text()); names = {c["id"]: c["name"] for c in data["categories"]}; words = lookup(names.values()); ids = json.loads((a.coco / "subset.json").read_text())
    truth = collections.defaultdict(list); size = {i["id"]: (i["width"], i["height"]) for i in data["images"]}
    for x in data["annotations"]:
        if not x["iscrowd"]: truth[x["image_id"]].append(x)
    for name in a.names:
        got = load(a.coco, name); lost = [i for i in ids if i not in got]
        if lost: print(f"{name}: {len(lost)} images missing"); continue
        n = collections.Counter(); emitted, unmapped = collections.Counter(), collections.Counter(); per = []
        for i in ids:
            w, h = size[i]; t = truth[i]; gt = np.array([[x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2], x["bbox"][1] + x["bbox"][3]] for x in t], float); label = np.array([names[x["category_id"]] for x in t])
            objects = sorted((o for o in got[i]["result"].get("objects") or [] if o.get("bbox")), key=lambda o: -(o.get("score") or 0)); seen = set(); objects = [o for o in objects if not (tuple(o["bbox"]) in seen or seen.add(tuple(o["bbox"])))]
            found = [category(o.get("name", ""), words) for o in objects]; emitted.update(str(o.get("name", "")).lower() for o in objects); unmapped.update(str(o.get("name", "")).lower() for o, c in zip(objects, found) if c is None)
            iou = overlap(np.array([o["bbox"] for o in objects], float) * [w / 1000, h / 1000, w / 1000, h / 1000], gt) if objects else np.zeros((0, len(gt)))
            any_name, right = matched(iou, np.ones(iou.shape, bool)), matched(iou, np.array([label == c for c in found]).reshape(iou.shape)); large = gt[:, 2:] - gt[:, :2]
            n.update(images=1, fired=bool(objects), detections=len(objects), truths=len(gt), any_name=any_name, right=right, mapped=sum(c is not None for c in found), scene=bool(got[i]["result"].get("scene"))); per.append((len(gt), any_name, right))
        per = np.array(per, float); draw = np.random.default_rng(0).integers(0, len(per), (1000, len(per))); s = per[draw].sum(1); ci = lambda k: np.round(np.percentile(s[:, k] / s[:, 0], [2.5, 97.5]), 3).tolist()
        print(json.dumps({"name": name, "images": n["images"], "share with a detection": round(n["fired"] / n["images"], 3), "detections per image": round(n["detections"] / n["images"], 2), "COCO boxes": n["truths"],
                          "box recall, any name": round(n["any_name"] / n["truths"], 3), "ci any": ci(1), "box recall, right name": round(n["right"] / n["truths"], 3), "ci right": ci(2), "precision of mapped names": round(n["right"] / max(1, n["mapped"]), 3), "detections with a COCO name": round(n["mapped"] / max(1, n["detections"]), 3),
                          "different names": len(emitted), "top names": emitted.most_common(12), "top unmapped": unmapped.most_common(a.unmapped)}, ensure_ascii=False))


p = argparse.ArgumentParser(); p.add_argument("command", choices=["download", "predict", "score"]); p.add_argument("names", nargs="*"); p.add_argument("--coco", type=Path, required=True); p.add_argument("--count", type=int, default=500)
p.add_argument("--name"); p.add_argument("--weights", type=Path); p.add_argument("--shard", default="0/1"); p.add_argument("--threads", type=int, default=1); p.add_argument("--unmapped", type=int, default=10)
if __name__ == "__main__":
    a = p.parse_intermixed_args(); globals()[a.command](a)
