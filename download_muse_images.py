import json, os, sys, urllib.request

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
d = json.load(open(r"dataset\muse_val.json"))

root = os.path.join("dataset", "refer_seg", "images", "mscoco", "images")
ok = skipped = failed = 0
for e in d[:N]:
    url = e["coco_url"]
    split = "train2017" if "train2017" in url else "val2017"
    folder = os.path.join(root, split)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, url.split("/")[-1])
    if os.path.exists(path):
        skipped += 1
        continue
    try:
        urllib.request.urlretrieve(url, path)
        ok += 1
    except Exception as ex:
        failed += 1
        print("FAILED", url, ex)

print(f"downloaded {ok}, already had {skipped}, failed {failed}")