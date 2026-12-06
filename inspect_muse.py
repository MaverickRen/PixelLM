import json

d = json.load(open(r"dataset\muse_val.json"))
e = d[0]
print("ENTRY KEYS:", list(e.keys()))
print("ann_list length:", len(e["ann_list"]))
print("ANN KEYS:", list(e["ann_list"][0].keys()))
for k, v in e.items():
    if k != "ann_list":
        print(k, "->", str(v)[:150])