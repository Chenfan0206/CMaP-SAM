import torch
import torch.nn as nn


cross_entropy_loss = nn.CrossEntropyLoss()
mse_loss = nn.MSELoss()



def dice_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
    ):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs, targets = inputs.flatten(1), targets.flatten(1)
    inputs = inputs.sigmoid()
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks




# def compute_objective(logit_mask, gt_mask):
#     bsz = logit_mask.size(0)
#     loss_bce = bce_with_logits_loss(logit_mask.squeeze(1), gt_mask.float())
#     loss_dice = dice_loss(logit_mask, gt_mask, bsz)
#     return loss_bce + loss_dice

def compute_objective(logit_mask, gt_mask, ignore_region=None,bce_weight=0.5):
    bsz = logit_mask.size(0)
    loss_bce = nn.BCEWithLogitsLoss(reduction="none")(logit_mask.squeeze(1), gt_mask.float())
    if ignore_region is not None:
        loss_bce = (loss_bce * (1-ignore_region))
    loss_bce = loss_bce.mean()
    
    if ignore_region is not None:
        logit_mask = logit_mask.squeeze(1) * (1-ignore_region)
        gt_mask = gt_mask * (1-ignore_region)
    loss_dice = dice_loss(logit_mask, gt_mask, bsz)
    
    return bce_weight*loss_bce + (1-bce_weight)* loss_dice


def compute_objective_multistage(logit_masks, gt_mask, ignore_region=None,bce_weight=0.5):
    if len(logit_masks) == 1:
        return compute_objective(logit_masks[0], gt_mask, ignore_region, bce_weight)
    if len(logit_masks) == 2:
        weights = [0.4, 0.6]
        loss = 0.
        for weight, logit_mask in zip(weights, logit_masks):
            loss += weight * compute_objective(logit_mask, gt_mask, ignore_region, bce_weight)
        return loss
    if len(logit_masks) == 3:
        weights = [0.2, 0.3, 0.5]
        loss = 0.
        for weight, logit_mask in zip(weights, logit_masks):
            loss += weight * compute_objective(logit_mask, gt_mask, ignore_region, bce_weight)
        return loss


def ensemble_logits(logit_masks):
    if len(logit_masks) == 1:
        return logit_masks[0]
    if len(logit_masks) == 2:
        weights = [0.4, 0.6]
        logit_mask = 0
        for weight, logit in zip(weights, logit_masks):
            logit_mask += weight * logit
        return logit_mask
    if len(logit_masks) == 3:
        weights = [0.2, 0.3, 0.5]
        logit_mask = 0
        for weight, logit in zip(weights, logit_masks):
            logit_mask += weight * logit
        return logit_mask
    
