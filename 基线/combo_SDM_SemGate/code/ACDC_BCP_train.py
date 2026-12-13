import argparse
from decimal import ConversionSyntax
import logging
from multiprocessing import reduction
import os
import random
import shutil
import sys
import time
import pdb
import cv2
import matplotlib.pyplot as plt
import imageio

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from torch.nn.modules.loss import CrossEntropyLoss
from torchvision import transforms
from tqdm import tqdm
from skimage.measure import label

from dataloaders.dataset import (BaseDataSets, RandomGenerator, TwoStreamBatchSampler, ThreeStreamBatchSampler)
from networks.net_factory import BCP_net, net_factory
from utils import losses, ramps, feature_memory, contrastive_losses, val_2d
from networks.modules_dual_strong import HeterogeneousDualStrongPerturb
from networks.modules_sdm import boundary_gate_supervised_loss_from_sdf, compute_sdf_batch, preserve_bn_running_stats, rectify_teacher_probs, sdm_supervised_loss

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default='/data/byh_data/SSNet_data/ACDC', help='Name of Experiment')
parser.add_argument('--exp', type=str, default='BCP', help='experiment_name')
parser.add_argument('--model', type=str, default='unet', help='model_name')
parser.add_argument('--pre_iterations', type=int, default=10000, help='maximum epoch number to train')
parser.add_argument('--max_iterations', type=int, default=30000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=24, help='batch_size per gpu')
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.01, help='segmentation network learning rate')
parser.add_argument('--patch_size', type=list,  default=[256, 256], help='patch size of network input')
parser.add_argument('--seed', type=int,  default=1337, help='random seed')
parser.add_argument('--num_classes', type=int,  default=4, help='output channel of network')
# label and unlabel
parser.add_argument('--labeled_bs', type=int, default=12, help='labeled_batch_size per gpu')
parser.add_argument('--labelnum', type=int, default=7, help='labeled data')
parser.add_argument('--u_weight', type=float, default=0.5, help='weight of unlabeled pixels')
# costs
parser.add_argument('--gpu', type=str,  default='0', help='GPU to use')
parser.add_argument('--consistency', type=float, default=0.1, help='consistency')
parser.add_argument('--consistency_rampup', type=float, default=200.0, help='consistency_rampup')
parser.add_argument('--magnitude', type=float,  default='6.0', help='magnitude')
parser.add_argument('--s_param', type=int,  default=6, help='multinum of random masks')
parser.add_argument('--val_interval', type=int, default=200, help='validation interval')
parser.add_argument('--sdm_weight', type=float, default=0.2, help='supervised SDM loss weight')
parser.add_argument('--use_sdm_rect', type=int, default=0, help='1 to rectify teacher pseudo-labels via SDM')
parser.add_argument('--sdm_rect_beta', type=float, default=0.35, help='max conflict blend factor')
parser.add_argument('--sdm_rect_rampup', type=float, default=5000.0, help='rampup iters for SDM rectification')
parser.add_argument('--sdm_steepness', type=float, default=10.0, help='sigmoid steepness on normalized SDF')
parser.add_argument('--sdm_radius', type=float, default=24.0, help='symmetric truncated SDF radius in px')
parser.add_argument('--gate_weight', type=float, default=0.1, help='supervised semantic boundary gate loss weight')
parser.add_argument('--gate_band_px', type=float, default=4.0, help='GT narrow boundary band half-width in px')
parser.add_argument('--resume_interval', type=int, default=2000, help='save crash-safe resume checkpoint every N iters')
parser.add_argument('--resume_drive_dir', type=str, default='', help='optional Google Drive mirror dir for resume checkpoints')

args = parser.parse_args()

dice_loss = losses.DiceLoss(n_classes=4)

def load_net(net, path):
    state = torch.load(str(path))
    net.load_state_dict(state['net'])

def load_net_opt(net, optimizer, path):
    state = torch.load(str(path))
    net.load_state_dict(state['net'])
    optimizer.load_state_dict(state['opt'])

def save_net_opt(net, optimizer, path):
    state = {
        'net':net.state_dict(),
        'opt':optimizer.state_dict(),
    }
    torch.save(state, str(path))

def get_ACDC_LargestCC(segmentation):
    class_list = []
    for i in range(1, 4):
        temp_prob = segmentation == i * torch.ones_like(segmentation)
        temp_prob = temp_prob.detach().cpu().numpy()
        labels = label(temp_prob)
        # -- with 'try'
        assert(labels.max() != 0)  # assume at least 1 CC
        largestCC = labels == np.argmax(np.bincount(labels.flat)[1:])+1
        class_list.append(largestCC * i)
    acdc_largestCC = class_list[0] + class_list[1] + class_list[2]
    return torch.from_numpy(acdc_largestCC).cuda()

def get_ACDC_2DLargestCC(segmentation):
    batch_list = []
    N = segmentation.shape[0]
    for i in range(0, N):
        class_list = []
        for c in range(1, 4):
            temp_seg = segmentation[i] #== c *  torch.ones_like(segmentation[i])
            temp_prob = torch.zeros_like(temp_seg)
            temp_prob[temp_seg == c] = 1
            temp_prob = temp_prob.detach().cpu().numpy()
            labels = label(temp_prob)          
            if labels.max() != 0:
                largestCC = labels == np.argmax(np.bincount(labels.flat)[1:])+1
                class_list.append(largestCC * c)
            else:
                class_list.append(temp_prob)
        
        n_batch = class_list[0] + class_list[1] + class_list[2]
        batch_list.append(n_batch)

    return torch.Tensor(batch_list).cuda()
    

def get_ACDC_masks(output, nms=0):
    probs = F.softmax(output, dim=1)
    _, probs = torch.max(probs, dim=1)
    if nms == 1:
        probs = get_ACDC_2DLargestCC(probs)      
    return probs

def get_current_consistency_weight(epoch):
    # Consistency ramp-up from https://arxiv.org/abs/1610.02242
    return 5* args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)

def update_model_ema(model, ema_model, alpha):
    model_state = model.state_dict()
    model_ema_state = ema_model.state_dict()
    new_dict = {}
    for key in model_state:
        if not torch.is_floating_point(model_state[key]):
            new_dict[key] = model_state[key].clone()
        else:
            new_dict[key] = alpha * model_ema_state[key] + (1 - alpha) * model_state[key]
    ema_model.load_state_dict(new_dict)

def generate_mask(img):
    batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
    loss_mask = torch.ones(batch_size, img_x, img_y).cuda()
    mask = torch.ones(img_x, img_y).cuda()
    patch_x, patch_y = int(img_x*2/3), int(img_y*2/3)
    w = np.random.randint(0, img_x - patch_x)
    h = np.random.randint(0, img_y - patch_y)
    mask[w:w+patch_x, h:h+patch_y] = 0
    loss_mask[:, w:w+patch_x, h:h+patch_y] = 0
    return mask.long(), loss_mask.long()

def random_mask(img, shrink_param=3):
    batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
    loss_mask = torch.ones(batch_size, img_x, img_y).cuda()
    x_split, y_split = int(img_x / shrink_param), int(img_y / shrink_param)
    patch_x, patch_y = int(img_x*2/(3*shrink_param)), int(img_y*2/(3*shrink_param))
    mask = torch.ones(img_x, img_y).cuda()
    for x_s in range(shrink_param):
        for y_s in range(shrink_param):
            w = np.random.randint(x_s*x_split, (x_s+1)*x_split-patch_x)
            h = np.random.randint(y_s*y_split, (y_s+1)*y_split-patch_y)
            mask[w:w+patch_x, h:h+patch_y] = 0
            loss_mask[:, w:w+patch_x, h:h+patch_y] = 0
    return mask.long(), loss_mask.long()

def contact_mask(img):
    batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
    loss_mask = torch.ones(batch_size, img_x, img_y).cuda()
    mask = torch.ones(img_x, img_y).cuda()
    patch_y = int(img_y *4/9)
    h = np.random.randint(0, img_y-patch_y)
    mask[h:h+patch_y, :] = 0
    loss_mask[:, h:h+patch_y, :] = 0
    return mask.long(), loss_mask.long()


def mix_loss(output, img_l, patch_l, mask, l_weight=1.0, u_weight=0.5, unlab=False):
    CE = nn.CrossEntropyLoss(reduction='none')
    img_l, patch_l = img_l.type(torch.int64), patch_l.type(torch.int64)
    output_soft = F.softmax(output, dim=1)
    image_weight, patch_weight = l_weight, u_weight
    if unlab:
        image_weight, patch_weight = u_weight, l_weight
    patch_mask = 1 - mask
    loss_dice = dice_loss(output_soft, img_l.unsqueeze(1), mask.unsqueeze(1)) * image_weight
    loss_dice += dice_loss(output_soft, patch_l.unsqueeze(1), patch_mask.unsqueeze(1)) * patch_weight
    loss_ce = image_weight * (CE(output, img_l) * mask).sum() / (mask.sum() + 1e-16) 
    loss_ce += patch_weight * (CE(output, patch_l) * patch_mask).sum() / (patch_mask.sum() + 1e-16)#loss = loss_ce
    return loss_dice, loss_ce

def patients_to_slices(dataset, patiens_num):
    ref_dict = None
    if "ACDC" in dataset:
        ref_dict = {"1": 32, "3": 68, "7": 136,
                    "14": 256, "21": 396, "28": 512, "35": 664, "70": 1312}
    elif "Prostate":
        ref_dict = {"2": 27, "4": 53, "8": 120,
                    "12": 179, "16": 256, "21": 312, "42": 623}
    else:
        print("Error")
    return ref_dict[str(patiens_num)]

def _atomic_torch_save(obj, dst_path):
    tmp_path = str(dst_path) + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, str(dst_path))


def _atomic_copy_file(src_path, dst_path):
    os.makedirs(os.path.dirname(str(dst_path)), exist_ok=True)
    tmp_path = str(dst_path) + ".tmp"
    shutil.copy2(str(src_path), tmp_path)
    os.replace(tmp_path, str(dst_path))


def _torch_load_full(path, map_location="cpu"):
    if not hasattr(np, "_core"):
        sys.modules.setdefault("numpy._core", np.core)
        for _sub in ("multiarray", "numeric", "_multiarray_umath", "umath", "fromnumeric"):
            if hasattr(np.core, _sub):
                sys.modules.setdefault(f"numpy._core.{_sub}", getattr(np.core, _sub))
    try:
        return torch.load(str(path), map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=map_location)


def _capture_rng_state():
    state = {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def _restore_rng_state(ckpt):
    try:
        if "py" in ckpt:
            random.setstate(ckpt["py"])
        if "np" in ckpt:
            np.random.set_state(ckpt["np"])
        if "torch" in ckpt:
            t_rng = ckpt["torch"]
            if torch.is_tensor(t_rng):
                t_rng = t_rng.detach().cpu().to(torch.uint8)
            torch.set_rng_state(t_rng)
        if torch.cuda.is_available() and "cuda" in ckpt:
            c_rng = ckpt["cuda"]
            if torch.is_tensor(c_rng):
                c_rng = c_rng.detach().cpu().to(torch.uint8)
            torch.cuda.set_rng_state(c_rng)
    except Exception as exc:
        logging.warning("[RESUME] Failed to restore RNG state (%s); continuing with current RNG", exc)


def _mirror_resume_files(snapshot_path, drive_dir, stage):
    if not drive_dir:
        return
    if drive_dir.startswith("/content/drive/") and not os.path.isdir("/content/drive/MyDrive"):
        return
    try:
        drv_stage = os.path.join(drive_dir, stage)
        os.makedirs(drv_stage, exist_ok=True)
        for fn in ("resume_latest.pth", "unet_best_model.pth", "best_val.txt"):
            sf = os.path.join(snapshot_path, fn)
            if os.path.isfile(sf):
                _atomic_copy_file(sf, os.path.join(drv_stage, fn))
        tlog = os.path.join(os.path.dirname(os.path.abspath(snapshot_path)), "train.log")
        if os.path.isfile(tlog):
            _atomic_copy_file(tlog, os.path.join(drive_dir, "train.log"))
    except Exception as exc:
        logging.warning("[RESUME] Drive mirror warning (%s): %s", stage, exc)


def pre_train(args, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    max_iterations = args.pre_iterations
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    pre_trained_model = os.path.join(pre_snapshot_path,'{}_best_model.pth'.format(args.model))
    labeled_sub_bs, unlabeled_sub_bs = int(args.labeled_bs/2), int((args.batch_size-args.labeled_bs) / 2)
     

    model = BCP_net(in_chns=1, class_num=num_classes)

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    db_train = BaseDataSets(base_dir=args.root_path,
                            split="train",
                            num=None,
                            transform=transforms.Compose([RandomGenerator(args.patch_size)]))
    db_val = BaseDataSets(base_dir=args.root_path, split="val")
    total_slices = len(db_train)
    labeled_slice = patients_to_slices(args.root_path,args.labelnum)
    print("Total slices is: {}, labeled slices is:{}".format(total_slices, labeled_slice))
    labeled_idxs = list(range(0, labeled_slice))
    unlabeled_idxs = list(range(labeled_slice, total_slices))
    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, args.batch_size, args.batch_size-args.labeled_bs)

    trainloader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)

    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)

    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("Start pre_training")
    logging.info("{} iterations per epoch".format(len(trainloader)))

    model.train()

    iter_num = 0
    best_performance = -1.0
    best_hd = 100
    resume_path = os.path.join(snapshot_path, 'resume_latest.pth')
    if os.path.isfile(resume_path):
        ckpt = _torch_load_full(resume_path, map_location='cuda' if torch.cuda.is_available() else 'cpu')
        model.load_state_dict(ckpt['net'])
        optimizer.load_state_dict(ckpt['opt'])
        iter_num = int(ckpt.get('iter_num', 0))
        best_performance = float(ckpt.get('best_performance', -1.0))
        _restore_rng_state(ckpt)
        logging.info('[RESUME pre_train] resumed from iter=%d/%d best_val=%.4f', iter_num, max_iterations, best_performance)
    max_epoch = max(1, (max_iterations - iter_num) // len(trainloader) + 2)
    iterator = tqdm(range(max_epoch), ncols=70)
    for _ in iterator:
        if iter_num >= max_iterations:
            iterator.close()
            break
        for _, sampled_batch in enumerate(trainloader):
            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()

            img_a, img_b = volume_batch[:labeled_sub_bs], volume_batch[labeled_sub_bs:args.labeled_bs]
            lab_a, lab_b = label_batch[:labeled_sub_bs], label_batch[labeled_sub_bs:args.labeled_bs]
            img_mask, loss_mask = generate_mask(img_a)
            gt_mixl = lab_a * img_mask + lab_b * (1 - img_mask)

            #-- original
            net_input = img_a * img_mask + img_b * (1 - img_mask)
            out_mixl = model(net_input)
            loss_dice, loss_ce = mix_loss(out_mixl, lab_a, lab_b, loss_mask, u_weight=1.0, unlab=True)
            with preserve_bn_running_stats(model):
                sdm_pre_lab, gate_pre_lab = model(torch.cat([img_a, img_b], dim=0), sdm_and_gate=True)
            target_sdf_pre = compute_sdf_batch(torch.cat([lab_a, lab_b], dim=0), radius_px=args.sdm_radius)
            loss_sdm_pre = F.smooth_l1_loss(sdm_pre_lab, target_sdf_pre, beta=0.1)
            loss_gate_pre = boundary_gate_supervised_loss_from_sdf(gate_pre_lab, target_sdf_pre, radius_px=args.sdm_radius, band_px=args.gate_band_px)
            loss = (loss_dice + loss_ce) / 2 + args.sdm_weight * loss_sdm_pre + args.gate_weight * loss_gate_pre            

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            iter_num += 1

            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/mix_dice', loss_dice, iter_num)
            writer.add_scalar('info/mix_ce', loss_ce, iter_num)     

            logging.info('iteration %d: loss: %f, mix_dice: %f, mix_ce: %f'%(iter_num, loss, loss_dice, loss_ce))
                
            if iter_num % 20 == 0:
                image = net_input[1, 0:1, :, :]
                writer.add_image('pre_train/Mixed_Image', image, iter_num)
                outputs = torch.argmax(torch.softmax(out_mixl, dim=1), dim=1, keepdim=True)
                writer.add_image('pre_train/Mixed_Prediction', outputs[1, ...] * 50, iter_num)
                labs = gt_mixl[1, ...].unsqueeze(0) * 50
                writer.add_image('pre_train/Mixed_GroundTruth', labs, iter_num)

            if iter_num > 0 and (iter_num % args.val_interval == 0 or iter_num == max_iterations):
                model.eval()
                metric_list = 0.0
                for _, sampled_batch in enumerate(valloader):
                    metric_i = val_2d.test_single_volume(sampled_batch["image"], sampled_batch["label"], model, classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_val)
                for class_i in range(num_classes-1):
                    writer.add_scalar('info/val_{}_dice'.format(class_i+1), metric_list[class_i, 0], iter_num)
                    writer.add_scalar('info/val_{}_hd95'.format(class_i+1), metric_list[class_i, 1], iter_num)

                performance = np.mean(metric_list, axis=0)[0]
                writer.add_scalar('info/val_mean_dice', performance, iter_num)

                if performance > best_performance:
                    best_performance = performance
                    save_mode_path = os.path.join(snapshot_path, 'iter_{}_dice_{}.pth'.format(iter_num, round(best_performance, 4)))
                    save_best_path = os.path.join(snapshot_path,'{}_best_model.pth'.format(args.model))
                    save_net_opt(model, optimizer, save_mode_path)
                    save_net_opt(model, optimizer, save_best_path)

                logging.info('iteration %d : mean_dice : %f' % (iter_num, performance))
                model.train()

            if getattr(args, 'resume_interval', 0) > 0 and iter_num > 0 and (iter_num % args.resume_interval == 0) and iter_num < max_iterations:
                _atomic_torch_save({
                    'iter_num': iter_num,
                    'best_performance': best_performance,
                    'net': model.state_dict(),
                    'opt': optimizer.state_dict(),
                    **_capture_rng_state(),
                }, os.path.join(snapshot_path, 'resume_latest.pth'))
                _mirror_resume_files(snapshot_path, getattr(args, 'resume_drive_dir', ''), 'pre_train')

            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()

def self_train(args ,pre_snapshot_path, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    max_iterations = args.max_iterations
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    pre_trained_model = os.path.join(pre_snapshot_path,'{}_best_model.pth'.format(args.model))
    labeled_sub_bs, unlabeled_sub_bs = int(args.labeled_bs/2), int((args.batch_size-args.labeled_bs) / 2)
     
    model = BCP_net(in_chns=1, class_num=num_classes)
    ema_model = BCP_net(in_chns=1, class_num=num_classes, ema=True)

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    db_train = BaseDataSets(base_dir=args.root_path,
                            split="train",
                            num=None,
                            transform=transforms.Compose([RandomGenerator(args.patch_size)]))
    db_val = BaseDataSets(base_dir=args.root_path, split="val")
    total_slices = len(db_train)
    labeled_slice = patients_to_slices(args.root_path,args.labelnum)
    print("Total slices is: {}, labeled slices is:{}".format(total_slices, labeled_slice))
    labeled_idxs = list(range(0, labeled_slice))
    unlabeled_idxs = list(range(labeled_slice, total_slices))
    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, args.batch_size, args.batch_size-args.labeled_bs)

    trainloader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)

    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)

    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    load_net(ema_model, pre_trained_model)
    load_net_opt(model, optimizer, pre_trained_model)
    logging.info("Loaded from {}".format(pre_trained_model))

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("Start self_training")
    logging.info("{} iterations per epoch".format(len(trainloader)))

    model.train()
    ema_model.train()

    ce_loss = CrossEntropyLoss()
    dual_strong = HeterogeneousDualStrongPerturb().cuda()
    sdm_stats = {'total_px': 0, 'conflict_px': 0, 'bg_to_fg': 0, 'fg_to_bg': 0, 'steps': 0}

    iter_num = 0
    best_performance = -1.0
    best_hd = 100
    resume_path = os.path.join(snapshot_path, 'resume_latest.pth')
    if os.path.isfile(resume_path):
        ckpt = _torch_load_full(resume_path, map_location='cuda' if torch.cuda.is_available() else 'cpu')
        model.load_state_dict(ckpt['net'])
        ema_model.load_state_dict(ckpt['ema'])
        optimizer.load_state_dict(ckpt['opt'])
        iter_num = int(ckpt.get('iter_num', 0))
        best_performance = float(ckpt.get('best_performance', -1.0))
        _restore_rng_state(ckpt)
        if 'sdm_stats' in ckpt and 'sdm_stats' in locals():
            sdm_stats.update(ckpt['sdm_stats'])
        logging.info('[RESUME self_train] resumed from iter=%d/%d best_val=%.4f', iter_num, max_iterations, best_performance)
    max_epoch = max(1, (max_iterations - iter_num) // len(trainloader) + 2)
    iterator = tqdm(range(max_epoch), ncols=70)
    for _ in iterator:
        if iter_num >= max_iterations:
            iterator.close()
            break
        for _, sampled_batch in enumerate(trainloader):
            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()

            img_a, img_b = volume_batch[:labeled_sub_bs], volume_batch[labeled_sub_bs:args.labeled_bs]
            uimg_a, uimg_b = volume_batch[args.labeled_bs:args.labeled_bs + unlabeled_sub_bs], volume_batch[args.labeled_bs + unlabeled_sub_bs:]
            ulab_a, ulab_b = label_batch[args.labeled_bs:args.labeled_bs + unlabeled_sub_bs], label_batch[args.labeled_bs + unlabeled_sub_bs:]
            lab_a, lab_b = label_batch[:labeled_sub_bs], label_batch[labeled_sub_bs:args.labeled_bs]
            with torch.no_grad():
                if args.use_sdm_rect == 1:
                    pre_a, sdm_a = ema_model(uimg_a, return_sdm=True)
                    pre_b, sdm_b = ema_model(uimg_b, return_sdm=True)
                    beta_now = args.sdm_rect_beta * ramps.sigmoid_rampup(iter_num, args.sdm_rect_rampup)
                    p_rect_a, st_a = rectify_teacher_probs(pre_a, sdm_a, beta_now, args.sdm_steepness)
                    p_rect_b, st_b = rectify_teacher_probs(pre_b, sdm_b, beta_now, args.sdm_steepness)
                    plab_a = get_ACDC_2DLargestCC((p_rect_a >= 0.5).long())
                    plab_b = get_ACDC_2DLargestCC((p_rect_b >= 0.5).long())
                    sdm_stats['steps'] += 1
                    for st_i in (st_a, st_b):
                        for k_i in ('total_px', 'conflict_px', 'bg_to_fg', 'fg_to_bg'):
                            sdm_stats[k_i] += st_i[k_i]
                else:
                    pre_a = ema_model(uimg_a)
                    pre_b = ema_model(uimg_b)
                    plab_a = get_ACDC_masks(pre_a, nms=1)
                    plab_b = get_ACDC_masks(pre_b, nms=1)
                img_mask, loss_mask = generate_mask(img_a)
                unl_label = ulab_a * img_mask + lab_a * (1 - img_mask)
                l_label = lab_b * img_mask + ulab_b * (1 - img_mask)
            consistency_weight = get_current_consistency_weight(iter_num//150)

            base_unl = uimg_a * img_mask + img_a * (1 - img_mask)
            base_l = img_b * img_mask + uimg_b * (1 - img_mask)
            net_input_unl = dual_strong.view_appearance(base_unl)
            net_input_l = dual_strong.view_appearance(base_l)
            net_input_unl_s2 = dual_strong.view_structural(base_unl)
            net_input_l_s2 = dual_strong.view_structural(base_l)
            out_unl = model(net_input_unl)
            out_l = model(net_input_l)
            out_unl_s2 = model(net_input_unl_s2)
            out_l_s2 = model(net_input_l_s2)
            unl_d1, unl_ce1 = mix_loss(out_unl, plab_a, lab_a, loss_mask, u_weight=args.u_weight, unlab=True)
            l_d1, l_ce1 = mix_loss(out_l, lab_b, plab_b, loss_mask, u_weight=args.u_weight)
            unl_d2, unl_ce2 = mix_loss(out_unl_s2, plab_a, lab_a, loss_mask, u_weight=args.u_weight, unlab=True)
            l_d2, l_ce2 = mix_loss(out_l_s2, lab_b, plab_b, loss_mask, u_weight=args.u_weight)
            loss_ce = 0.5 * (unl_ce1 + unl_ce2 + l_ce1 + l_ce2)
            loss_dice = 0.5 * (unl_d1 + unl_d2 + l_d1 + l_d2)
            loss_mut = 0.2 * consistency_weight * (dual_strong.mutual_loss(out_unl, out_unl_s2) + dual_strong.mutual_loss(out_l, out_l_s2))
            with preserve_bn_running_stats(model):
                sdm_lab, gate_lab = model(torch.cat([img_a, img_b], dim=0), sdm_and_gate=True)
            target_sdf = compute_sdf_batch(torch.cat([lab_a, lab_b], dim=0), radius_px=args.sdm_radius)
            loss_sdm = F.smooth_l1_loss(sdm_lab, target_sdf, beta=0.1)
            loss_gate = boundary_gate_supervised_loss_from_sdf(gate_lab, target_sdf, radius_px=args.sdm_radius, band_px=args.gate_band_px)
            loss = (loss_dice + loss_ce) / 2 + loss_mut + args.sdm_weight * loss_sdm + args.gate_weight * loss_gate

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            iter_num += 1
            update_model_ema(model, ema_model, 0.99)

            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/mix_dice', loss_dice, iter_num)
            writer.add_scalar('info/mix_ce', loss_ce, iter_num)
            writer.add_scalar('info/consistency_weight', consistency_weight, iter_num)     

            logging.info('iteration %d: loss: %f, mix_dice: %f, mix_ce: %f'%(iter_num, loss, loss_dice, loss_ce))
                
            if iter_num % 20 == 0:
                image = net_input_unl[1, 0:1, :, :]
                writer.add_image('train/Un_Image', image, iter_num)
                outputs = torch.argmax(torch.softmax(out_unl, dim=1), dim=1, keepdim=True)
                writer.add_image('train/Un_Prediction', outputs[1, ...] * 50, iter_num)
                labs = unl_label[1, ...].unsqueeze(0) * 50
                writer.add_image('train/Un_GroundTruth', labs, iter_num)

                image_l = net_input_l[1, 0:1, :, :]
                writer.add_image('train/L_Image', image_l, iter_num)
                outputs_l = torch.argmax(torch.softmax(out_l, dim=1), dim=1, keepdim=True)
                writer.add_image('train/L_Prediction', outputs_l[1, ...] * 50, iter_num)
                labs_l = l_label[1, ...].unsqueeze(0) * 50
                writer.add_image('train/L_GroundTruth', labs_l, iter_num)

            if iter_num > 0 and (iter_num % args.val_interval == 0 or iter_num == max_iterations):
                model.eval()
                metric_list = 0.0
                for _, sampled_batch in enumerate(valloader):
                    metric_i = val_2d.test_single_volume(sampled_batch["image"], sampled_batch["label"], model, classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_val)
                for class_i in range(num_classes-1):
                    writer.add_scalar('info/val_{}_dice'.format(class_i+1), metric_list[class_i, 0], iter_num)
                    writer.add_scalar('info/val_{}_hd95'.format(class_i+1), metric_list[class_i, 1], iter_num)

                performance = np.mean(metric_list, axis=0)[0]
                writer.add_scalar('info/val_mean_dice', performance, iter_num)

                if performance > best_performance:
                    best_performance = performance
                    save_mode_path = os.path.join(snapshot_path, 'iter_{}_dice_{}.pth'.format(iter_num, round(best_performance, 4)))
                    save_best_path = os.path.join(snapshot_path,'{}_best_model.pth'.format(args.model))
                    torch.save(model.state_dict(), save_mode_path)
                    torch.save(model.state_dict(), save_best_path)
                    with open(os.path.join(snapshot_path, 'best_val.txt'), 'w', encoding='utf-8') as bf:
                        bf.write(f'{best_performance:.6f}\n')

                logging.info('iteration %d : mean_dice : %f' % (iter_num, performance))
                model.train()

            if getattr(args, 'resume_interval', 0) > 0 and iter_num > 0 and (iter_num % args.resume_interval == 0) and iter_num < max_iterations:
                _rstate = {
                    'iter_num': iter_num,
                    'best_performance': best_performance,
                    'net': model.state_dict(),
                    'ema': ema_model.state_dict(),
                    'opt': optimizer.state_dict(),
                    **_capture_rng_state(),
                }
                if 'sdm_stats' in locals():
                    _rstate['sdm_stats'] = dict(sdm_stats)
                _atomic_torch_save(_rstate, os.path.join(snapshot_path, 'resume_latest.pth'))
                if best_performance >= 0:
                    with open(os.path.join(snapshot_path, 'best_val.txt'), 'w', encoding='utf-8') as bf:
                        bf.write(f'{best_performance:.6f}\n')
                _mirror_resume_files(snapshot_path, getattr(args, 'resume_drive_dir', ''), 'self_train')

            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break
    import json
    if sdm_stats['total_px'] > 0:
        sdm_stats['conflict_pct'] = round(sdm_stats['conflict_px'] * 100.0 / sdm_stats['total_px'], 4)
        sdm_stats['bg_to_fg_per_step'] = round(sdm_stats['bg_to_fg'] / max(1, sdm_stats['steps']), 2)
        sdm_stats['fg_to_bg_per_step'] = round(sdm_stats['fg_to_bg'] / max(1, sdm_stats['steps']), 2)
    with open(os.path.join(snapshot_path, 'mech_stats.json'), 'w', encoding='utf-8') as mf:
        json.dump({
            'mode': 'sdm_sem_gate',
            'use_sdm_rect': args.use_sdm_rect,
            'sdm_weight': args.sdm_weight,
            'sdm_radius': args.sdm_radius,
            'gate_weight': args.gate_weight,
            'gate_band_px': args.gate_band_px,
            'offset_px': 4.0,
            'band_tau': 0.35,
            **sdm_stats,
        }, mf, indent=2)
    writer.close()


if __name__ == "__main__":
    if args.deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)

    # -- path to save models
    pre_snapshot_path = "./model/BCP/ACDC_{}_{}_labeled/pre_train".format(args.exp, args.labelnum)
    self_snapshot_path = "./model/BCP/ACDC_{}_{}_labeled/self_train".format(args.exp, args.labelnum)
    for snapshot_path in [pre_snapshot_path, self_snapshot_path]:
        if not os.path.exists(snapshot_path):
            os.makedirs(snapshot_path)
    shutil.copy('../code/ACDC_BCP_train.py', self_snapshot_path)

    #Pre_train
    logging.basicConfig(filename=pre_snapshot_path+"/log.txt", level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    pre_train(args, pre_snapshot_path)

    #Self_train
    logging.basicConfig(filename=self_snapshot_path+"/log.txt", level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    self_train(args, pre_snapshot_path, self_snapshot_path)

    


