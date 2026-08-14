import torch


def test_compute_consistency_loss_cpu_zero_branch():
    from train import compute_consistency_loss, args

    args.cfg = {'num_classes': 21}

    # No foreground detections: background score dominates.
    conf = torch.zeros(2, 10, 21, device='cpu')
    conf[:, :, 0] = 1.0
    loc = torch.zeros(2, 10, 4, device='cpu')
    conf_flip = conf.clone()
    loc_flip = loc.clone()
    criterion = torch.nn.KLDivLoss(size_average=False, reduce=False)

    loss = compute_consistency_loss(conf, loc, conf_flip, loc_flip, criterion)

    assert loss.device.type == 'cpu'
