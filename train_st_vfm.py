import argparse
import random
import os
from st_vfm import build_st_vfm
from trainer import TrainLoop

import torch

from data_loader import build_data_loaders
from cli_utils import add_dict_to_argparser

import torch as th
import numpy as np


def setup_init(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    th.cuda.manual_seed(seed)
    th.backends.cudnn.benchmark = False
    th.backends.cudnn.deterministic = True

def dev(device_id='0'):
    """Select a CUDA device if available, otherwise use CPU."""
    if th.cuda.is_available():
        return th.device('cuda:{}'.format(device_id))
    return th.device("cpu")

def create_argparser():
    defaults = dict(
        # experimental settings
        task = 'short',
        dataset = 'Crowd',
        mode='prompting', # ['training','prompting','testing']
        file_load_path = '',
        used_data = '',
        process_name = 'process_name',
        prompt_ST = 1,
        his_len = 6,
        pred_len = 6,
        few_ratio = 1.0,
        stage = 0,

        # model settings
        mask_ratio = 0.5,
        patch_size = 2,
        t_patch_size = 2,
        size = 'middle',
        no_qkv_bias = 0,
        pos_emb = 'SinCos',
        num_memory_spatial = 512,
        num_memory_temporal = 512,
        conv_num = 3,
        prompt_content = 's_p_c',

        # pretrain settings
        random=True,
        mask_strategy = 'random', # ['random','causal','frame','tube']
        mask_strategy_random = 'batch', # ['none','batch']

        # training parameters
        lr=1e-3,
        min_lr = 1e-5,
        early_stop = 5,
        weight_decay=1e-6,
        batch_size=256,
        log_interval=20,
        total_epoches = 200,
        device_id='0',
        machine = 'machine_name',
        clip_grad = 0.05,
        lr_anneal_steps = 200,
        batch_size_1 = 64,
        batch_size_2 = 32,
        batch_size_3 = 16,

        weight = 0.1

    )
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    parser.add_argument("--data-dir", default="datasets")
    parser.add_argument("--checkpoint", default="checkpoints/dinov2_vits14_reg4_pretrain.pth")
    parser.add_argument("--fusion", choices=("cross_prompt", "mean"), default="cross_prompt")
    parser.add_argument("--cross-prompt-depth", type=int)
    parser.add_argument("--workers", type=int, default=4)
    return parser

torch.multiprocessing.set_sharing_strategy('file_system')

def main():

    args = create_argparser().parse_args()
    if (args.his_len, args.pred_len, args.patch_size, args.t_patch_size) != (6, 6, 2, 2):
        raise ValueError("The released short-horizon model requires 6 history and 6 forecast steps with patch sizes of 2")
    if args.cross_prompt_depth is None:
        small_dataset = args.dataset in ("BikeNYC", "TaxiNYC")
        args.cross_prompt_depth = 1 if small_dataset or args.fusion == "mean" else 2
    if args.cross_prompt_depth < 1:
        raise ValueError("--cross-prompt-depth must be positive")
    if "*" in args.dataset:
        raise ValueError("Train one model per dataset with this entry point")
    from torch.utils.tensorboard import SummaryWriter
    setup_init(100)

    data, test_data, val_data, args.scaler = build_data_loaders(args)
    assert args.his_len + args.pred_len == args.seq_len

    if args.few_ratio < 1.0:
        if args.few_ratio == 0.0:
            args.mode = 'testing' # just evaluation on the test set
        else:
            args.mode = 'prompting' # with prompt-tuning

    args.folder = 'Dataset_{}_Task_{}_FewRatio_{}_LR_{}_weight_{}/'.format(args.dataset, args.task, args.few_ratio, args.lr, args.weight)

    if args.mode in ['training','prompting']:
        if args.prompt_ST != 0:
            args.folder = 'Prompt_'+args.folder
        else:
            args.folder = 'Pretrain_'+args.folder
    else:
        args.folder = 'Test_'+args.folder

    args.folder = f"{args.fusion}_{args.folder}"
    args.model_path = './experiments/{}'.format(args.folder)
    logdir = "./logs/{}".format(args.folder)
    os.makedirs(os.path.join(args.model_path, 'model_save'), exist_ok=True)

    writer = SummaryWriter(log_dir = logdir,flush_secs=5)
    device = dev(args.device_id)


    model = build_st_vfm(
        args=args, pretrained_path=args.checkpoint, num_grid=args.num_grid, device=device
    ).to(device)

    if args.prompt_ST == 1:

        args.mask_strategy_random = 'none'
        args.mask_strategy = 'temporal'
        args.mask_ratio = (args.pred_len+0.0) / (args.pred_len+args.his_len)

    for (name, para) in model.named_parameters():
        para.requires_grad = False
        if 'net' in name:
            if 'patch_embed' in name or 'adapter' in name:
                para.requires_grad = True
        if 'decoder_blocks' in name or 'cross_attn_blocks' in name or 'Embedding.temporal_embedding' in name \
            or 'decoder_embed' in name or 'mask_token' in name\
              or 'decoder_norm' in name or 'Embedding_24.temporal_embedding' in name:
                # or 'proj_cat' in name:
            para.requires_grad = True


    TrainLoop(
        args = args,
        writer = writer,
        model=model,
        data=data,
        test_data=test_data,
        val_data=val_data,
        device=device,
        early_stop = args.early_stop,
    ).run_loop()

if __name__ == "__main__":
    main()
