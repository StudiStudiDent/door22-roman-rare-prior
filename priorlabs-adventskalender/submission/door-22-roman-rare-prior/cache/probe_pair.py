"""Probe: course vs rare3 — do binary tables carry identical y for the same generator state?"""
import torch
from src.prior_course import sample_prior_batch
from src.prior_rare3 import sample_rare3_batch

gen_c, gen_r = torch.Generator().manual_seed(2402), torch.Generator().manual_seed(2402)
bc = sample_prior_batch(500, gen=gen_c, prior_mode="course")
br = sample_rare3_batch(500, gen=gen_r)

three = bc["num_classes"] == 3
binary = ~three
print("nc==3:", int(three.sum()), " nc==2:", int(binary.sum()))
print("x identical:", torch.equal(bc["x"], br["x"]))
print("split identical:", torch.equal(bc["train_test_split_index"], br["train_test_split_index"]))
print("binary y identical:", torch.equal(bc["y"][binary], br["y"][binary]))
print("three y identical:", torch.equal(bc["y"][three], br["y"][three]))

# counts check on binary tables of rare3
cnts = [sorted(torch.bincount(br["y"][i].long(), minlength=3).tolist()) for i in torch.nonzero(binary).flatten().tolist()[:50]]
from collections import Counter
print("binary sorted-count histogram (first 50):", Counter(map(tuple, cnts)))
# and on the course side
cnts_c = [sorted(torch.bincount(bc["y"][i].long(), minlength=3).tolist()) for i in torch.nonzero(binary).flatten().tolist()[:50]]
print("course sorted-count histogram (first 50):", Counter(map(tuple, cnts_c)))
# three-class counts on rare3 side
cnts3 = [sorted(torch.bincount(br["y"][i].long(), minlength=3).tolist()) for i in torch.nonzero(three).flatten().tolist()[:80]]
print("rare3 three-class sorted-count histogram (first 80):", Counter(map(tuple, cnts3)))
cnts3c = [sorted(torch.bincount(bc["y"][i].long(), minlength=3).tolist()) for i in torch.nonzero(three).flatten().tolist()[:80]]
print("course three-class sorted-count histogram (first 80):", Counter(map(tuple, cnts3c)))