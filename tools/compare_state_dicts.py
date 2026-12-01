#!/usr/bin/env python3
import argparse

import torch


parser = argparse.ArgumentParser()
parser.add_argument("first")
parser.add_argument("second")
args = parser.parse_args()

a = torch.load(args.first, map_location="cpu")
b = torch.load(args.second, map_location="cpu")
if set(a) != set(b):
    raise SystemExit("STATE_DICT_KEYS_DIFFER")
diffs = []
for key in a:
    if not torch.equal(a[key], b[key]):
        diffs.append((key, float((a[key] - b[key]).abs().max())))
print("tensor_count={} different_tensors={} max_abs_diff={}".format(
    len(a), len(diffs), max((item[1] for item in diffs), default=0.0)))
for item in diffs[:10]:
    print(item[0], item[1])
raise SystemExit(1 if diffs else 0)
