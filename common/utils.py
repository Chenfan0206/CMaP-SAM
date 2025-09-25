r""" Helper functions """
import os
import random
import numpy as np
from PIL import Image, ImageDraw

import torch
import numpy as np
import torch.distributed as dist

def fix_randseed(seed):
    r""" Set random seeds for reproducibility """
    if seed is None:
        seed = int(random.random() * 1e5)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def mean(x):
    return sum(x) / len(x) if len(x) > 0 else 0.0


def to_cuda(batch):
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            batch[key] = value.cuda()
    return batch

def to_accelerator(batch,accelerator):
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            batch[key] = value.to(accelerator.device)
    return batch


def to_cpu(tensor):
    return tensor.detach().clone().cpu()

def find_free_port():
    """
    Used for distributed learning
    """
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    return get_rank() == 0


def save_on_master(*args, **kwargs):
    if is_main_process():
        torch.save(*args, **kwargs)


def reduce_metric(metric, average=True):
    world_size = get_world_size()
    if world_size < 2:
        return metric
    with torch.no_grad():
        if not metric.is_contiguous():
            metric = metric.contiguous()
        # dist.barrier()
        dist.all_reduce(metric)
        if average:
            metric /= world_size
    return metric

def get_random_points_from_mask(mask, n=5):
        h,w = mask.shape
        view_mask = mask.reshape(h*w)
        non_zero_idx = view_mask.nonzero()[:,0]
        selected_idx = torch.randperm(len(non_zero_idx))[:n]
        non_zero_idx = non_zero_idx[selected_idx]
        # import pdb; pdb.set_trace()
        y = torch.div(non_zero_idx , w)
        x = (non_zero_idx % w)
        return torch.cat((x[:,None], y[:,None]), dim=1).cpu().numpy()


def random_accelerate(velocity, maxAcceleration, dist='uniform'):
    speed, angle = velocity
    d_speed, d_angle = maxAcceleration

    if dist == 'uniform':
        speed += np.random.uniform(-d_speed, d_speed)
        angle += np.random.uniform(-d_angle, d_angle)
    elif dist == 'guassian':
        speed += np.random.normal(0, d_speed / 2)
        angle += np.random.normal(0, d_angle / 2)
    else:
        raise NotImplementedError(f'Distribution type {dist} is not supported.')

    return (speed, angle)




def get_random_velocity(max_speed, dist='uniform'):
    if dist == 'uniform':
        speed = np.random.uniform(max_speed)
    elif dist == 'guassian':
        speed = np.abs(np.random.normal(0, max_speed / 2))
    else:
        raise NotImplementedError(f'Distribution type {dist} is not supported.')

    angle = np.random.uniform(0, 2 * np.pi)
    return (speed, angle)






def get_masked_ratio(mask):
    """
    Calculate the masked ratio.
    mask: Expected a binary PIL image, where 0 and 1 represent
          masked(invalid) and valid pixel values.
    """
    hist = mask.histogram()
    return hist[0] / np.prod(mask.size)

def set_model_mode(model, training):
    if hasattr(model, 'module'):
        if training:
            model.module.set_train_mode()
        else:
            model.module.set_val_mode()
    else:
        if training:
            model.set_train_mode()
        else:
            model.set_val_mode()
            
def set_model_mode_refiner(model, training):
    
    if hasattr(model, 'module'):
        if training:
            model.module.set_refiner_trainable()
            model.module.set_train_mode_refiner()
        else:
            model.module.set_val_mode()
    else:
        if training:
            model.set_refiner_trainable()
            model.set_train_mode_refiner()
        else:
            model.set_val_mode()

def get_trainable_state_dict(model, all_trainable_parameter_name):
    if hasattr(model, 'module'):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
    return {k: v for k, v in state_dict.items() if k in all_trainable_parameter_name}