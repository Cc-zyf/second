#!/usr/bin/env python3
import importlib.util, math
from pathlib import Path
import torch
import torch.nn.functional as F

root=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location("dcdt_runner",root/"runs/dcdt/run.py")
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
device=torch.device("cuda")
student=m.Student(root/"weights/vit_base_patch16_224.pth").to(device).train()
teachers=m.TeacherPair(student).to(device).eval()
cg=m.ConfidenceHead(16).to(device).train(); cb=m.ConfidenceHead(64).to(device).train()
opt=torch.optim.Adam(list(student.parameters())+list(cg.parameters())+list(cb.parameters()),lr=.01)
xl=torch.rand(2,1,256,256,device=device); yl=(torch.rand(2,1,256,256,device=device)>.8).float()
xu=torch.rand(2,1,256,256,device=device)
sl=student(xl)[0]; su=student(xu)[0]
with torch.no_grad(): pg,pb,fg,fb=teachers(xu)
zg,zb=cg(fg,pg),cb(fb,pb); alpha=torch.softmax(torch.cat([zg,zb],1),1)
ag,ab=alpha[:,0:1],alpha[:,1:2]; pseudo=ag*pg+ab*pb
sup=F.binary_cross_entropy_with_logits(sl,yl); uns=F.binary_cross_entropy_with_logits(su,pseudo)
c=m.symmetric_bernoulli_kl(pg,pb).mean(); beta=math.log(1/.6)/max(float(c),1e-6)
cons=F.mse_loss(pg,pb); loss=sup+.01*uns+torch.exp(-beta*c.detach())*cons
opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
dtrg=(ag.detach()*pg).sum()/(pg.sum()+1e-6); dtrb=(ab.detach()*pb).sum()/(pb.sum()+1e-6)
dom=bool(dtrg>=dtrb); m.ema_pair(student.global_branch,teachers.global_teacher,dom)
m.ema_pair(student.boundary_branch,teachers.boundary_teacher,not dom)
print("DCDT_TRAIN_STEP_OK","loss",round(loss.item(),6),"dominant","global" if dom else "boundary",
      "gpu_peak_mb",round(torch.cuda.max_memory_allocated()/1024**2,1))
