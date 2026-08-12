import os
import json
import misc as misc
import time
import torch
from mmcv import Config
from mmdet3d_plugin import *
import pytorch_lightning as pl
from argparse import ArgumentParser
from LightningTools.pl_model import pl_model
from LightningTools.dataset_dm import DataModule
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.profiler import SimpleProfiler
from pytorch_lightning.strategies.ddp import DDPStrategy
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
import shutil
import torch.distributed as dist


def is_main_process():
    if not dist.is_available() or not dist.is_initialized():
        return True     
    return dist.get_rank() == 0


def parse_config():
    parser = ArgumentParser()
    parser.add_argument('--config_path', default='./configs/semantic_kitti.py')
    parser.add_argument('--ckpt_path', default=None)
    parser.add_argument('--seed', type=int, default=42, help='random seed point')
    parser.add_argument('--log_folder', default='semantic_kitti')
    parser.add_argument('--save_path', default=None)
    parser.add_argument('--test_mapping', action='store_true')
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--log_every_n_steps', type=int, default=100)
    parser.add_argument('--check_val_every_n_epoch', type=int, default=1)
    parser.add_argument(
        '--max_steps',
        type=int,
        default=None,
        help='override config.training_steps (useful for end-to-end smoke runs)',
    )
    parser.add_argument('--pretrain', action='store_true')
    parser.add_argument(
        '--smoke_test',
        action='store_true',
        help='run forward/backward steps without validation or checkpoints',
    )

    args = parser.parse_args()
    cfg = Config.fromfile(args.config_path)

    if args.max_steps is not None:
        if args.max_steps <= 0:
            parser.error('--max_steps must be positive')
        cfg.training_steps = args.max_steps

    cfg.update(vars(args))
    return args, cfg

if __name__ == '__main__':
    args, config = parse_config()
    log_folder = config['log_folder']
    misc.check_path(log_folder)

    misc.check_path(os.path.join(log_folder, 'tensorboard'))
    tb_logger = pl_loggers.TensorBoardLogger(
        save_dir=log_folder,
        name='tensorboard'
    )

    config.dump(os.path.join(log_folder, 'config.py'))
    profiler = SimpleProfiler(dirpath=log_folder, filename="profiler.txt")

    seed = config.seed
    pl.seed_everything(seed)
    num_gpu = torch.cuda.device_count()
    model = pl_model(config)
    find_unused_parameters = config.get('find_unused_parameters', None)
    if find_unused_parameters is None:
        voxdet_model = getattr(model, "model", None)
        find_unused_parameters = bool(getattr(voxdet_model, "use_flow_lss", False))

    # Debug: print total/FGFA trainable params
    def count_params(mod):
        return sum(p.numel() for p in mod.parameters() if p.requires_grad)
    total_trainable = count_params(model)
    voxdet = getattr(model, "model", None)
    fgfa = getattr(voxdet, "fgfa_adaptive_aggregator", None) if voxdet is not None else None
    fgfa_trainable = count_params(fgfa) if fgfa is not None else 0
    print(f"Trainable params total = {total_trainable/1e6:.3f} M")
    print(f"Trainable params FGFA  = {fgfa_trainable/1e6:.6f} M "
          f"({fgfa_trainable} params)")
    if fgfa is not None and hasattr(fgfa, "embedding") and hasattr(fgfa.embedding, "net"):
        w = fgfa.embedding.net[0].weight.detach().float()
        print(f"Adaptive FGFA embedding.0.weight: mean={w.mean():.4f}, std={w.std():.4f}, max_abs={w.abs().max():.4f}")
    
    data_dm = DataModule(config)

    checkpoint_callback = ModelCheckpoint(
        monitor='val/mIoU',
        mode='max',
        save_last=True,
        filename='best')
    
    if not config.eval:
        # Log dataset/dataloader size seen by this run.
        data_dm.setup(stage='fit')
        train_loader = data_dm.train_dataloader()
        print(f"len(train_dataset) = {len(train_loader.dataset)}")
        print(f"len(train_dataloader) = {len(train_loader)}")

        resume_ckpt = config.get('ckpt_path', None)
        if resume_ckpt is not None:
            print(f"Resuming training from checkpoint: {resume_ckpt}")

        callbacks = [LearningRateMonitor(logging_interval='step')]
        if not config.smoke_test:
            callbacks.insert(0, checkpoint_callback)
        trainer = pl.Trainer(
            devices=[i for i in range(num_gpu)],
            strategy=DDPStrategy(
                accelerator='gpu',
                find_unused_parameters=find_unused_parameters
            ),
            max_steps=config.training_steps,
            resume_from_checkpoint=resume_ckpt,
            callbacks=callbacks,
            logger=tb_logger,
            profiler=profiler,
            sync_batchnorm=True,
            log_every_n_steps=config['log_every_n_steps'],
            check_val_every_n_epoch=config['check_val_every_n_epoch'],
            enable_checkpointing=not config.smoke_test,
            limit_val_batches=0 if config.smoke_test else 1.0,
            num_sanity_val_steps=0 if config.smoke_test else 2,
        )
        # Log effective train batches after Trainer is created.
        limit_tb = trainer.limit_train_batches
        if isinstance(limit_tb, int):
            effective_train_batches = min(limit_tb, len(train_loader))
        else:
            effective_train_batches = int(len(train_loader) * float(limit_tb))
        print(f"limit_train_batches = {limit_tb}")
        print(f"effective_train_batches_this_epoch = {effective_train_batches}")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        training_started = time.monotonic()
        trainer.fit(model=model, datamodule=data_dm)
        elapsed_seconds = time.monotonic() - training_started
        if torch.cuda.is_available():
            resource_state = torch.tensor(
                [
                    float(torch.cuda.max_memory_allocated()),
                    float(torch.cuda.max_memory_reserved()),
                    float(elapsed_seconds),
                ],
                dtype=torch.float64,
                device=torch.device('cuda', torch.cuda.current_device()),
            )
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(resource_state, op=dist.ReduceOp.MAX)
            resource_values = resource_state.detach().cpu().tolist()
        else:
            resource_values = [0.0, 0.0, float(elapsed_seconds)]
        if trainer.is_global_zero:
            with open(os.path.join(log_folder, 'run_resources.json'), 'w') as handle:
                json.dump(
                    {
                        'elapsed_seconds': resource_values[2],
                        'peak_allocated_bytes_per_gpu': resource_values[0],
                        'peak_reserved_bytes_per_gpu': resource_values[1],
                        'visible_gpu_count': num_gpu,
                    },
                    handle,
                    indent=2,
                    sort_keys=True,
                )
    else:
        trainer = pl.Trainer(
            devices=[i for i in range(num_gpu)],
            strategy=DDPStrategy(
                accelerator='gpu',
                find_unused_parameters=find_unused_parameters
            ),
            logger=tb_logger,
            profiler=profiler
        )
        trainer.test(model=model, datamodule=data_dm, ckpt_path=config['ckpt_path'])





    
