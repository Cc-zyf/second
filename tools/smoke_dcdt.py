#!/usr/bin/env python3
import importlib.util
from pathlib import Path
import torch

root=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location("dcdt_runner",root/"runs/dcdt/run.py")
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
device=torch.device("cuda")
student=mod.Student(root/"weights/vit_base_patch16_224.pth").to(device).eval()
teachers=mod.TeacherPair(student).to(device).eval()
cg=mod.ConfidenceHead(16).to(device).eval(); cb=mod.ConfidenceHead(64).to(device).eval()
x=torch.zeros(1,1,256,256,device=device)
with torch.no_grad():
    fused,g,b,a=student(x)
    pg,pb,fg,fb=teachers(x)
    zg,zb=cg(fg,pg),cb(fb,pb)
    alpha=torch.softmax(torch.cat([zg,zb],1),1)
    pseudo=alpha[:,0:1]*pg+alpha[:,1:2]*pb
assert fused.shape==g.shape==b.shape==a.shape==pg.shape==pb.shape==pseudo.shape==(1,1,256,256)
print("DCDT_OK",tuple(fused.shape),"global_feature",tuple(fg.shape),
      "boundary_feature",tuple(fb.shape),"gpu_peak_mb",round(torch.cuda.max_memory_allocated()/1024**2,1))
