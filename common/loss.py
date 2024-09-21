import torch
import torch.nn as nn


cross_entropy_loss = nn.CrossEntropyLoss()
mse_loss = nn.MSELoss()
bce_with_logits_loss = nn.BCEWithLogitsLoss()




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




def compute_objective(logit_mask, gt_mask):
    bsz = logit_mask.size(0)
    loss_bce = bce_with_logits_loss(logit_mask.squeeze(1), gt_mask.float())
    loss_dice = dice_loss(logit_mask, gt_mask, bsz)
    return loss_bce + loss_dice