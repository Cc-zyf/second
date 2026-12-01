#!/usr/bin/env python3
"""测量 6 个对比方法单步训练（forward+backward）的 GPU 显存峰值。

用法:
    python tools/bench_gpu_mem.py                 # 全部方法
    python tools/bench_gpu_mem.py --only bcp abd  # 指定方法
    python tools/bench_gpu_mem.py --budget 10000  # 预算(MB), 超出即停止该方法的 batch 试探

说明:
- 只测量显存, 不读数据、不写任何权重, 对原始代码与数据集零修改。
- 峰值取 torch.cuda.max_memory_allocated()（分配峰值）+ reserved（缓存池峰值）。
- 双网络方法按“两个网络都参与反传”测, 双教师方法按“2 个教师前向(no_grad)+1 个学生前向反传”测。
"""

import argparse
import copy
import gc
import sys
import traceback
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parent.parent
CMP = PROJECT / "对比"

Results = []


def mb(x):
    return x / 1024 / 1024


def clear():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def step_report(name, note, bs, inp_size, fn):
    """执行一次训练步并记录显存"""
    clear()
    try:
        fn()
        torch.cuda.synchronize()
        alloc = mb(torch.cuda.max_memory_allocated())
        resv = mb(torch.cuda.max_memory_reserved())
        Results.append((name, note, bs, inp_size, alloc, resv, "ok"))
        print(f"  bs={bs:<3} {inp_size:>4}²  peak_alloc={alloc:7.0f}MB  reserved={resv:7.0f}MB")
        return alloc
    except RuntimeError as e:
        msg = str(e).split("\n")[0][:80]
        Results.append((name, note, bs, inp_size, None, None, "OOM"))
        print(f"  bs={bs:<3} {inp_size:>4}²  OOM/ERROR: {msg}")
        clear()
        return None


# ---------------------------------------------------------------- 各方法构造
def bench_mt(sizes):
    sys.path.insert(0, str(CMP / "MeanTeacher_SSL4MIS" / "code"))
    from networks.unet import UNet

    for size in sizes:
        for bs in [8, 12, 16, 24]:
            clear()
            net = UNet(in_chns=3, class_num=2).cuda()
            opt = torch.optim.SGD(net.parameters(), lr=1e-3)
            x = torch.randn(bs, 3, size, size, device="cuda")
            y = torch.randint(0, 2, (bs, size, size), device="cuda")

            def run():
                opt.zero_grad()
                out = net(x)
                loss = torch.nn.functional.cross_entropy(out, y)
                loss.backward()
                opt.step()

            step_report("MeanTeacher", f"UNet {sum(p.numel() for p in net.parameters())/1e6:.1f}M", bs, size, run)
            del net, opt, x, y
            clear()


def bench_dual_unet(tag, code_dir, num_classes, in_ch, sizes, bs_list):
    sys.path.insert(0, str(code_dir))
    from networks.unet import UNet_2d

    for size in sizes:
        for bs in bs_list:
            clear()
            nets = [UNet_2d(in_chns=in_ch, class_num=num_classes).cuda() for _ in range(2)]
            opts = [torch.optim.SGD(n.parameters(), lr=1e-3) for n in nets]
            x = torch.randn(bs, in_ch, size, size, device="cuda")
            y = torch.randint(0, num_classes, (bs, size, size), device="cuda")

            def run():
                for n, o in zip(nets, opts):
                    o.zero_grad()
                    out = n(x)
                    torch.nn.functional.cross_entropy(out, y).backward()
                    o.step()

            step_report(tag, f"2×UNet_2d {sum(p.numel() for p in nets[0].parameters())/1e6:.1f}M each", bs, size, run)
            del nets, opts, x, y
            clear()


def bench_csc(tag, pkg_dir, cfg_path, size, bs_list):
    sys.path.insert(0, str(pkg_dir))
    import yaml
    from csc_pa.models.model_helper import ModelBuilder

    cfg = yaml.safe_load(open(cfg_path))
    net_cfg = copy.deepcopy(cfg["net"])
    net_cfg["sync_bn"] = False          # 单卡不用 SyncBN
    net_cfg["encoder"]["kwargs"].pop("sync_bn", None)

    for bs in bs_list:
        clear()
        try:
            net = ModelBuilder(net_cfg).cuda()
        except Exception as e:
            print(f"  构建失败: {str(e)[:120]}")
            return
        opt = torch.optim.SGD(net.parameters(), lr=1e-3)
        x = torch.randn(bs, 3, size, size, device="cuda")
        x2 = torch.randn(bs, 3, size, size, device="cuda")

        empty = torch.empty(0, 512, device="cuda")

        def run():
            opt.zero_grad()
            if tag == "CSC-PA":
                enc = net.encoder(x)
                out = net.decoder(list(enc), empty, empty)
                logits = out["pred"]
            else:
                logits = _forward_logits(net, x)
            logits = torch.nn.functional.interpolate(logits, size=(size, size), mode="bilinear", align_corners=False)
            logits.mean().backward()
            opt.step()

        step_report(tag, f"ResNet50+Deeplabv3+ {sum(p.numel() for p in net.parameters())/1e6:.1f}M", bs, size, run)
        del net, opt, x, x2
        clear()


def _forward_logits(net, x):
    """兼容 U2PL 系 ModelBuilder 的 forward 签名差异（部分版本需要 memobank 参数）。"""
    try:
        out = net(x)
    except TypeError:
        enc = net.encoder(x)
        out = net.decoder(list(enc) if isinstance(enc, (tuple, list)) else enc)
    return out[0] if isinstance(out, (tuple, list)) else out


def bench_dcdt(sizes, bs_list):
    sys.path.insert(0, str(CMP / "DCDT"))
    from models.TransUnet import TransUNetV2
    from models.attention_unet import AttU_Net

    for size in sizes:
        for bs in bs_list:
            clear()
            try:
                teacherB = AttU_Net(img_ch=1, output_ch=1).cuda().eval()
                teacherA = TransUNetV2(img_size=size, in_channels=1, base_channels=128, num_classes=1).cuda().eval()
                student = TransUNetV2(img_size=size, in_channels=1, base_channels=128, num_classes=1).cuda()
            except Exception as e:
                print(f"  构建失败: {str(e)[:120]}")
                return
            opt = torch.optim.SGD(student.parameters(), lr=1e-3)
            x = torch.randn(bs, 1, size, size, device="cuda")

            def run():
                with torch.no_grad():
                    _ = teacherA(x)
                    _ = teacherB(x)
                opt.zero_grad()
                out = student(x)
                logits = out[0] if isinstance(out, (tuple, list)) else out
                logits.mean().backward()
                opt.step()

            nparam = sum(p.numel() for p in teacherA.parameters()) + sum(p.numel() for p in teacherB.parameters()) + sum(p.numel() for p in student.parameters())
            step_report("DCDT", f"TransUNetV2+AttUNet+Student {nparam/1e6:.1f}M total", bs, size, run)
            del teacherA, teacherB, student, opt, x
            clear()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["mt", "bcp", "abd", "csc", "ra", "dcdt"])
    ap.add_argument("--budget", type=int, default=10000, help="显存预算 MB")
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    print(f"GPU: {torch.cuda.get_device_name(0)}  总显存 {mb(torch.cuda.get_device_properties(0).total_memory):.0f}MB  预算 {args.budget}MB\n")

    if "mt" in args.only:
        print("[MeanTeacher] 输入 3ch, 256")
        bench_mt([256])
    if "bcp" in args.only:
        print("\n[BCP] 输入 1ch, 256 (双网络同时反传)")
        bench_dual_unet("BCP", CMP / "BCP" / "code", 2, 1, [256], [8, 12, 16])
    if "abd" in args.only:
        print("\n[ABD] 输入 1ch, 256 (双网络同时反传, 含位移算子近似)")
        bench_dual_unet("ABD", CMP / "ABD" / "code", 2, 1, [256], [8, 12, 16])
    if "csc" in args.only:
        print("\n[CSC-PA] 输入 3ch, 513 (ResNet50+Deeplabv3+ + 双向跨图注意力)")
        bench_csc("CSC-PA", CMP / "CSC-PA", CMP / "CSC-PA" / "experiments" / "BUSI" / "semi_config_aug_1_2.yaml", 513, [2, 4, 6])
    if "ra" in args.only:
        print("\n[RA-BUSSeg] 输入 3ch, 512")
        bench_csc("RA-BUSSeg", CMP / "RA-BUSSeg", CMP / "RA-BUSSeg" / "experiments" / "busi" / "1_2" / "config.yaml", 512, [2, 4, 6])
    if "dcdt" in args.only:
        print("\n[DCDT] 输入 1ch, 224 (2 教师前向 + 学生反传)")
        bench_dcdt([224], [2, 4, 6])

    print("\n================ 汇总 ================")
    print(f"{'方法':<12}{'bs':>4}{'输入':>7}{'peak_alloc':>12}{'reserved':>11}  备注")
    for name, note, bs, size, a, r, st in Results:
        if st == "ok":
            flag = "" if a <= args.budget else "  << 超预算"
            print(f"{name:<12}{bs:>4}{size:>6}²{a:>11.0f}MB{r:>10.0f}MB{flag}  {note}")
        else:
            print(f"{name:<12}{bs:>4}{size:>6}²{'OOM':>12}{'-':>11}  {note}")


if __name__ == "__main__":
    torch.cuda.init()
    sys.exit(main())
