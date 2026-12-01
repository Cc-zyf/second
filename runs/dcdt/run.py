#!/usr/bin/env python3
"""DCDT paper-faithful reconstruction for the project's fixed 2-D splits.

The public repository does not contain an executable implementation matching
the final paper (DLCGM is absent and its scripts use private paths / different
hyperparameters). This runner reconstructs Eqs. (1)-(15) and reuses the
released TransUNet global branch and Attention U-Net boundary branch.
"""
import argparse
import copy
import json
import logging
import math
import os
import random
import sys
from collections import deque
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
PROJECT = Path(__file__).resolve().parents[2]
CODE = PROJECT / "对比" / "DCDT"
DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"
RESULT = CODE / "result"
sys.path[:0] = [str(PROJECT), str(CODE)]

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from models.attention_unet import AttU_Net
from models.transunet_v2_localvit_final_fixed_v6_fixed import TransUNetV2
from semi.common import dice_iou_hd95
from semi.repro import code_fingerprint, reproducibility_config, set_seed, sha256_file


class ManifestImages(Dataset):
    def __init__(self, root, manifest, split, labeled, train, size=256, buswhu=False):
        self.root, self.split = Path(root), split
        self.names = [x for x in Path(manifest).read_text(encoding="utf-8").splitlines() if x]
        self.labeled, self.train, self.size = labeled, train, size
        self.buswhu = buswhu
        self._mask_map = self._load_mask_map() if buswhu else {}

    def _split_dirname(self):
        if self.split == "val" and self.buswhu:
            return "validation"
        return self.split

    def _load_mask_map(self):
        import csv
        mapping = {}
        for dirname in ("train", "validation", "test"):
            meta = self.root / dirname / "metadata.csv"
            if not meta.is_file():
                continue
            with meta.open(encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    mapping[Path(row["image_file_name"]).name] = Path(row["mask_file_name"]).name
        return mapping

    def __len__(self): return len(self.names)
    def __getitem__(self, idx):
        name = self.names[idx]
        src = self._split_dirname()
        img_dir = "images" if self.buswhu else "img"
        mask_dir = "masks" if self.buswhu else "mask"
        image = Image.open(self.root / src / img_dir / name).convert("L")
        mask_name = self._mask_map.get(name, name) if self.buswhu else name
        mask = Image.open(self.root / src / mask_dir / mask_name).convert("L") if self.labeled else None
        if self.train:
            if random.random() < .5:
                image = ImageOps.mirror(image)
                if mask is not None: mask = ImageOps.mirror(mask)
            if random.random() < .5:
                image = ImageOps.flip(image)
                if mask is not None: mask = ImageOps.flip(mask)
            k = random.randrange(4)
            if k:
                image = image.rotate(90*k, resample=Image.BILINEAR)
                if mask is not None: mask = mask.rotate(90*k, resample=Image.NEAREST)
            # Paper: random reshaping/cropping, followed by resize to 256x256.
            w, h = image.size
            scale = random.uniform(.8, 1.0)
            cw, ch = max(1, int(w*scale)), max(1, int(h*scale))
            left = random.randint(0, w-cw); top = random.randint(0, h-ch)
            box = (left, top, left+cw, top+ch)
            image = image.crop(box)
            if mask is not None: mask = mask.crop(box)
        original_mask = None if mask is None else np.asarray(mask, dtype=np.uint8)
        image = image.resize((self.size, self.size), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(image, dtype=np.float32).copy()/255.0).unsqueeze(0)
        if mask is None: return x
        if self.train:
            mask = mask.resize((self.size, self.size), Image.NEAREST)
            y = torch.from_numpy((np.asarray(mask, dtype=np.uint8).copy() >= 128).astype(np.float32)).unsqueeze(0)
        else:
            y = torch.from_numpy((original_mask >= 128).astype(np.float32)).unsqueeze(0)
        return x, y


class Student(nn.Module):
    def __init__(self, vit_weights):
        super().__init__()
        self.global_branch = TransUNetV2(img_size=256, in_channels=1, num_classes=1,
                                         vit_weights=str(vit_weights) if vit_weights else None)
        # The released adapter rebuilds positional embeddings for img_size but
        # leaves timm PatchEmbed's runtime assertion at its default 224.
        self.global_branch.vit.vit.patch_embed.img_size = (256, 256)
        self.boundary_branch = AttU_Net(img_ch=1, output_ch=1)
        self.fusion = nn.Conv2d(2, 1, 1)
    @staticmethod
    def local_logits(prob): return torch.logit(prob.clamp(1e-5, 1-1e-5))
    def forward(self, x):
        g = self.global_branch(x)
        b = self.local_logits(self.boundary_branch(x))
        a = torch.sigmoid(self.fusion(torch.cat([g, b], 1)))
        return a*g + (1-a)*b, g, b, a


class ConfidenceHead(nn.Module):
    """DLCGM Eqs. (3)-(4): feature evidence x prediction evidence -> confidence logit."""
    def __init__(self, channels):
        super().__init__()
        self.feature = nn.Sequential(nn.Conv2d(channels, 1, 1), nn.BatchNorm2d(1), nn.ReLU())
        self.prediction = nn.Sequential(nn.Conv2d(1, 1, 3, padding=1), nn.Sigmoid())
        self.point = nn.Conv2d(1, 1, 1)
        self.spatial = nn.Conv2d(1, 1, 3, padding=1)
    def forward(self, feature, probability):
        f = F.interpolate(feature, size=probability.shape[-2:], mode="bilinear", align_corners=False)
        evidence = self.feature(f) * self.prediction(probability)
        return self.point(evidence) + self.spatial(evidence)


class TeacherPair(nn.Module):
    def __init__(self, student):
        super().__init__()
        self.global_teacher = copy.deepcopy(student.global_branch)
        self.boundary_teacher = copy.deepcopy(student.boundary_branch)
        for p in self.parameters(): p.requires_grad_(False)
        self.g_feature = None; self.b_feature = None
        self.global_teacher.dec4.layer.register_forward_hook(self._save_global)
        self.boundary_teacher.Up_conv2.register_forward_hook(self._save_boundary)
    def _save_global(self, _m, _i, o): self.g_feature = o
    def _save_boundary(self, _m, _i, o): self.b_feature = o
    @torch.no_grad()
    def forward(self, x):
        g_logit = self.global_teacher(x)
        b_prob = self.boundary_teacher(x)
        return torch.sigmoid(g_logit), b_prob, self.g_feature, self.b_feature


def symmetric_bernoulli_kl(p, q):
    # 数值稳定版：clamp 到更安全的范围，并对 KL 项做截断，
    # 避免教师分支概率极端（接近 0/1）时 log 溢出为 inf 进而产生 NaN。
    eps = 1e-6
    p = p.clamp(eps, 1 - eps)
    q = q.clamp(eps, 1 - eps)
    log_p = torch.log(p)
    log_1mp = torch.log1p(-p)
    log_q = torch.log(q)
    log_1mq = torch.log1p(-q)
    pq = p * (log_p - log_q) + (1 - p) * (log_1mp - log_1mq)
    qp = q * (log_q - log_p) + (1 - q) * (log_1mq - log_1mp)
    return pq + qp


@torch.no_grad()
def ema_pair(student_branch, teacher, dominant, alpha_t=.99, alpha_s=.95, tau=.2):
    for sp, tp in zip(student_branch.parameters(), teacher.parameters()):
        old_s, old_t = sp.data.clone(), tp.data.clone()
        tp.data.copy_(alpha_t*old_t + (1-alpha_t)*old_s)
        if dominant:
            sp.data.copy_(alpha_s*old_s + (1-alpha_s)*tp.data + tau*(old_s-old_t))
    # Keep BN statistics synchronized without applying residual arithmetic to counters.
    for sb, tb in zip(student_branch.buffers(), teacher.buffers()):
        if torch.is_floating_point(tb): tb.data.mul_(alpha_t).add_((1-alpha_t)*sb.data)
        else: tb.data.copy_(sb.data)


def cycle(loader):
    while True:
        yield from loader


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); rows=[]
    for x,y in loader:
        logits=model(x.to(device))[0]
        pred=(torch.sigmoid(logits)[0,0]>=.5).cpu().numpy().astype(np.uint8)
        gt=y[0,0].numpy().astype(np.uint8)
        pred=np.asarray(Image.fromarray(pred).resize((gt.shape[1],gt.shape[0]),Image.NEAREST))
        rows.append(dice_iou_hd95(pred,gt))
    return tuple(float(np.mean([r[i] for r in rows])) for i in range(3))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset",choices=["BUSI","DDTI","TN3K","BUSI-WHU"],required=True)
    ap.add_argument("--ratio",choices=["10","20"],required=True)
    ap.add_argument("--epochs",type=int,default=500)
    ap.add_argument("--batch",type=int,default=4)
    ap.add_argument("--lr",type=float,default=.01)
    ap.add_argument("--seed",type=int,default=1337)
    ap.add_argument("--tag",default="seedfix-r1")
    ap.add_argument("--vit-weights",default=str(PROJECT/"weights"/"vit_base_patch16_224.pth"))
    ap.add_argument("--dry-run",action="store_true")
    args=ap.parse_args()
    if args.batch<2 or args.batch%2: raise ValueError("DCDT batch must be an even number >=2")
    set_seed(args.seed)
    split=SPLITS/args.dataset/f"seed{args.seed}"; root=DATA/args.dataset
    lab=split/f"labeled_{args.ratio}.txt"; unlab=split/f"unlabeled_{args.ratio}.txt"
    out=RESULT/args.dataset/f"{args.ratio}pct"/f"seed{args.seed}"/args.tag; out.mkdir(parents=True,exist_ok=True)
    half=args.batch//2
    buswhu = args.dataset == "BUSI-WHU"
    lab_ds=ManifestImages(root,lab,"train",True,True,buswhu=buswhu)
    unlab_ds=ManifestImages(root,unlab,"train",False,True,buswhu=buswhu)
    val_ds=ManifestImages(root,split/"val.txt","val",True,False,buswhu=buswhu)
    test_ds=ManifestImages(root,split/"test.txt","test",True,False,buswhu=buswhu)
    common=dict(num_workers=0,pin_memory=True)
    lab_loader=DataLoader(lab_ds,batch_size=half,shuffle=True,drop_last=True,
                          generator=torch.Generator().manual_seed(args.seed),**common)
    unlab_loader=DataLoader(unlab_ds,batch_size=half,shuffle=True,drop_last=True,
                            generator=torch.Generator().manual_seed(args.seed+1),**common)
    val_loader=DataLoader(val_ds,batch_size=1,shuffle=False,
                          generator=torch.Generator().manual_seed(args.seed+2),**common)
    test_loader=DataLoader(test_ds,batch_size=1,shuffle=False,
                           generator=torch.Generator().manual_seed(args.seed+3),**common)
    vit=Path(args.vit_weights); vit_exists=vit.is_file()
    config={
      "method":"DCDT","paper":"Neurocomputing 2025","implementation_status":"paper-faithful reconstruction",
      "upstream_limitation":"public repository lacks final-paper DLCGM and executable paper hyperparameters",
      "dataset":args.dataset,"ratio":f"{args.ratio}%","n_labeled":len(lab_ds),"n_unlabeled":len(unlab_ds),
      "epochs":args.epochs,"batch":args.batch,"labeled_bs":half,"input":[256,256],
      "optimizer":"Adam","lr":args.lr,"lr_schedule":"poly(power=0.9)",
      "lambda_unsup":"0.1*exp(-5*(1-t/tmax)^2)","alpha_teacher":.99,"alpha_student":.95,
      "residual_tau":.2,"architecture":"TransUNet global + Attention U-Net boundary + DLCGM",
      "teacher_initialization":"copies of corresponding student branches at experiment start",
      "vit_weights":str(vit),"vit_weights_present":vit_exists,"seed":args.seed,"split_dir":str(split),
      "selection":"best validation Dice; test never selects","hd95_note":"raw original-image pixels; recompute at fixed grid for paper table",
      "reproducibility":reproducibility_config(args.seed),
      "code_fingerprint":code_fingerprint([Path(__file__),CODE/"models"/"transunet_v2_localvit_final_fixed_v6_fixed.py",
                                            CODE/"models"/"attention_unet.py",PROJECT/"semi"/"common.py"]),
      "outer_split_manifest_sha256":sha256_file(PROJECT/"SPLIT_MANIFEST.json"),
      "subset_split_info_sha256":sha256_file(split/"split_info.json")}
    (out/"config.json").write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding="utf-8")
    steps_per_epoch=math.ceil((len(lab_ds)+len(unlab_ds))/args.batch)
    if args.dry_run:
        print(json.dumps({"status":"ready" if vit_exists else "missing_vit_weights","output":str(out),
                          "labeled":len(lab_ds),"unlabeled":len(unlab_ds),"val":len(val_ds),"test":len(test_ds),
                          "steps_per_epoch":steps_per_epoch,"total_steps":steps_per_epoch*args.epochs},ensure_ascii=False)); return
    if not vit_exists: raise FileNotFoundError(f"required ViT weights missing: {vit}")
    logging.basicConfig(filename=str(out/"train.log"),level=logging.INFO,
                        format="[%(asctime)s] %(message)s",datefmt="%H:%M:%S")
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    device=torch.device("cuda")
    student=Student(vit).to(device); teachers=TeacherPair(student).to(device)
    conf_g=ConfidenceHead(16).to(device); conf_b=ConfidenceHead(64).to(device)
    optimizer=torch.optim.Adam(list(student.parameters())+list(conf_g.parameters())+list(conf_b.parameters()),lr=args.lr)
    total_steps=steps_per_epoch*args.epochs; global_step=0; best=-1.; c_history=deque(maxlen=steps_per_epoch)
    lit,uit=cycle(lab_loader),cycle(unlab_loader); metrics=out/"metrics.jsonl"
    for epoch in range(1,args.epochs+1):
        student.train(); conf_g.train(); conf_b.train(); teachers.eval()
        for _ in range(steps_per_epoch):
            global_step+=1; xl,yl=next(lit); xu=next(uit)
            xl,yl,xu=xl.to(device),yl.to(device),xu.to(device)
            sl=student(xl)[0]; su=student(xu)[0]
            with torch.no_grad(): pg,pb,fg,fb=teachers(xu)
            zg=conf_g(fg.detach(),pg.detach()); zb=conf_b(fb.detach(),pb.detach())
            alpha=torch.softmax(torch.cat([zg,zb],1),1); ag,ab=alpha[:,0:1],alpha[:,1:2]
            pseudo=ag*pg.detach()+ab*pb.detach()
            sup=F.binary_cross_entropy_with_logits(sl,yl)
            uns=F.binary_cross_entropy_with_logits(su,pseudo)
            c=symmetric_bernoulli_kl(pg,pb).mean()
            c_val=float(c)
            # NaN 防护：若 KL 已溢出，跳过该步的更新（保护权重不被污染）。
            if not math.isfinite(c_val):
                logging.warning("step=%d KL=inf/nan, skipping optimizer update", global_step)
                continue
            c_history.append(c_val)
            median=max(float(np.median(c_history)),1e-6); beta=math.log(1/.6)/median
            gamma=torch.exp(-beta*c.detach())
            cons=F.mse_loss(pg,pb)
            progress=global_step/total_steps; lambda_u=.1*math.exp(-5*(1-progress)**2)
            loss=sup+lambda_u*uns+gamma*cons
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            dtr_g=(ag.detach()*pg).sum()/(pg.sum()+1e-6); dtr_b=(ab.detach()*pb).sum()/(pb.sum()+1e-6)
            dom_g=bool(dtr_g>=dtr_b)
            ema_pair(student.global_branch,teachers.global_teacher,dom_g)
            ema_pair(student.boundary_branch,teachers.boundary_teacher,not dom_g)
            lr=args.lr*(1-global_step/total_steps)**.9
            for group in optimizer.param_groups: group["lr"]=lr
            if global_step%20==0:
                logging.info("epoch=%d step=%d loss=%.6f sup=%.6f uns=%.6f cons=%.6f lambda_u=%.6f dominant=%s lr=%.8f",
                             epoch,global_step,loss.item(),sup.item(),uns.item(),cons.item(),lambda_u,"global" if dom_g else "boundary",lr)
        d,iou,hd=evaluate(student,val_loader,device)
        row={"epoch":epoch,"iteration":global_step,"val_dice":d,"val_iou":iou,"val_hd95_raw_px":hd}
        with metrics.open("a",encoding="utf-8") as f:f.write(json.dumps(row)+"\n")
        logging.info("validation epoch=%d dice=%.6f iou=%.6f hd95_raw_px=%.6f",epoch,d,iou,hd)
        torch.save({"student":student.state_dict(),"confidence_global":conf_g.state_dict(),
                    "confidence_boundary":conf_b.state_dict(),"epoch":epoch,"config":config},out/"last.pth")
        if d>best:
            best=d; torch.save({"student":student.state_dict(),"confidence_global":conf_g.state_dict(),
                                "confidence_boundary":conf_b.state_dict(),"epoch":epoch,"val_dice":d,
                                "config":config},out/"best.pth")
    logging.info("training finished best_val_dice=%.6f",best)
    checkpoint=torch.load(out/"best.pth",map_location=device)
    student.load_state_dict(checkpoint["student"])
    d,iou,hd=evaluate(student,test_loader,device)
    test_result={"checkpoint_epoch":checkpoint["epoch"],"test_dice":d,"test_iou":iou,
                 "test_hd95_raw_px":hd,"selection_rule":"checkpoint selected only by validation Dice"}
    (out/"test_metrics.json").write_text(json.dumps(test_result,indent=2),encoding="utf-8")
    logging.info("final test dice=%.6f iou=%.6f hd95_raw_px=%.6f",d,iou,hd)


if __name__=="__main__": main()
