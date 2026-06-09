import os
import time
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim

import random
import warnings
import logging
import numpy as np
import json
import gc
from datetime import datetime

from utils.mid_metrics import cc, sim, kldiv
from utils.options import parser
from utils.bulid_models import build_model
from utils.build_datasets import build_dataset

warnings.simplefilter("ignore")
os.environ['NUMEXPR_MAX_THREADS'] = '64'

args = parser.parse_args()

torch.cuda.set_device(int(args.gpu))


date_time = datetime.now().strftime('%Y%m%d-%H:%M:%S')

ckpts = f'ckpts/{args.category}/{args.network}_{date_time}/'
if not os.path.exists(ckpts):
    os.makedirs(ckpts)

log_file = os.path.join(ckpts + "/train_log_%s.txt" % (args.network, ))
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', filename=log_file)

console = logging.StreamHandler()
console.setLevel(logging.INFO)
console.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
logging.getLogger('').addHandler(console)

# saving config list
logging.info('*'*50)
logging.info(f'[Train Model] ----> {ckpts[6:-1]}')
for arg, value in vars(args).items():
    logging.info(f'%-15s: %s', arg, value)
logging.info('*'*50)


def main():
    # global args, best_score
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    os.environ["CUDA_LAUNCH_BLOCKING"] = args.gpu

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    model = build_model(args=args)
    model = model.cuda()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params: {trainable_params:,} ≈ {trainable_params / 1e6:.4f} M")

    params = model.parameters()

    cudnn.benchmark = True

    optimizer = torch.optim.Adam(params, args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # optionally resume from a checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            checkpoint = torch.load(args.resume)
            args.start_epoch = checkpoint['epoch']
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optim_dict'])
            if 'scheduler_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_dict'])
            print("=> loaded checkpoint '{}' (epoch {})"
                  .format(args.resume, checkpoint['epoch']))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))

    train_loader, valid_loader, _ = build_dataset(args=args)

    criterion = nn.BCELoss().cuda()

    best_loss = float('inf')
    file_name = os.path.join(ckpts, 'model_best_%s.tar' % (args.network, ))
    for epoch in range(args.start_epoch, args.epochs):
        torch.cuda.empty_cache()
        gc.collect()

        # train for one epoch
        train_loss = train(
                train_loader, model, criterion, optimizer, epoch)

        valid_loss = validate(
                valid_loader, model, criterion)

        # Update learning rate scheduler
        scheduler.step()

        # remember best lost and save checkpoint
        best_loss = min(valid_loss, best_loss)
        file_name_last = os.path.join(ckpts, 'model_epoch_%d.tar' % (epoch + 1, ))
        torch.save({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'optim_dict': optimizer.state_dict(),
            'scheduler_dict': scheduler.state_dict(),
            'valid_loss': valid_loss,
        }, file_name_last)

        if valid_loss == best_loss:
            torch.save({
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'optim_dict': optimizer.state_dict(),
                'scheduler_dict': scheduler.state_dict(),
                'valid_loss': valid_loss,
            }, file_name)

        current_lr = optimizer.param_groups[0]['lr']
        msg = 'Epoch: {:02d} | LR: {:.6f} | Train loss {:.4f} | Valid loss {:.4f}'.format(
                epoch+1, current_lr, train_loss, valid_loss)
        logging.info(msg)


def train(train_loader, model, criterion, optimizer, epoch):
    losses = AverageMeter()

    # switch to train mode
    train_len = len(train_loader)
    model.train()
    start = time.time()
    
    accumulation_steps = 4
    optimizer.zero_grad()
    
    for i, (input, target) in enumerate(train_loader):
        input = input.cuda()
        target = target.cuda()
        
        # Clamp target to strictly [0, 1] to prevent BCELoss float32 precision assertions
        target = torch.clamp(target, 0.0, 1.0)

        # compute output
        output, _ = model(input)
        
        # Squeeze channel dimension for compatibility with mid_metrics
        output_sq = output.squeeze(1)
        target_sq = target.squeeze(1)
        
        # Composite Loss: BCE + 5.0 * KLD - 2.0 * CC
        loss_bce = criterion(output, target)
        loss_kld = kldiv(output_sq, target_sq)
        loss_cc = cc(output_sq, target_sq)
        
        loss = loss_bce + (5.0 * loss_kld) - (2.0 * loss_cc)
        
        # Scale loss to support gradient accumulation
        loss = loss / accumulation_steps
        losses.update(loss.item() * accumulation_steps, target.size(0))

        loss.backward()

        if (i+1) % accumulation_steps == 0 or (i+1) == train_len:
            optimizer.step()
            optimizer.zero_grad()

        del input, target, output, output_sq, target_sq

        interval = 10
        if (i+1) % interval == 0:
            msg = 'Training Epoch {:03d}  Iter/Total = {:04d}/{:04d}  Loss {:.6f} in {:.3f}s'.format(epoch+1, i+1, train_len, losses.avg, time.time() - start)
            start = time.time()
            logging.info(msg)

    return losses.avg


def validate(valid_loader, model, criterion):
    losses = AverageMeter()

    # switch to evaluate mode
    model.eval()

    start = time.time()
    metrics = [0, 0, 0]
    with torch.no_grad():
        for i, (input, target) in enumerate(valid_loader):
            input = input.cuda()
            target = target.cuda()
            
            # Clamp target to strictly [0, 1] to prevent BCELoss float32 precision assertions
            target = torch.clamp(target, 0.0, 1.0)

            # compute output
            output, _ = model(input)

            output_sq = output.squeeze(1)
            target_sq = target.squeeze(1)

            # Composite Loss
            loss_bce = criterion(output, target)
            loss_kld = kldiv(output_sq, target_sq)
            loss_cc = cc(output_sq, target_sq)
            
            loss = loss_bce + (5.0 * loss_kld) - (2.0 * loss_cc)
            
            # measure accuracy and record loss
            losses.update(loss.item(), target.size(0))

            # valid metrics printing
            metrics[0] = metrics[0] + cc(output_sq, target_sq)
            metrics[1] = metrics[1] + sim(output_sq, target_sq)
            metrics[2] = metrics[2] + kldiv(output_sq, target_sq)

            msg = 'Validating Iter {:03d} Loss {:.6f} || CC {:4f}  SIM {:4f}  KLD {:4f} in {:.3f}s'.format(i + 1,
                                                                                                           losses.avg,
                                                                                                           metrics[0] / (i + 1),
                                                                                                           metrics[1] / (i + 1),
                                                                                                           metrics[2] / (i + 1),
                                                                                                           time.time() - start)
            start = time.time()

            del input, target, output, output_sq, target_sq, loss
            gc.collect()

            interval = 10
            if (i + 1) % interval == 0:
                logging.info(msg)

    return losses.avg


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


if __name__ == '__main__':
    # train
    main()

    # evaluate
    from evaluate_metrics import predict_metrics
    file_name = f'{ckpts}model_best_{args.network}.tar'
    _, _, test_loader = build_dataset(args=args)

    model = build_model(args=args)
    model = model.cuda()

    checkpoint = torch.load(file_name)
    model.load_state_dict(checkpoint['state_dict'])

    predict_metrics(test_loader, model, ckpts)
