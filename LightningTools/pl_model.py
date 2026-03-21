import os
import torch
import numpy as np
import pytorch_lightning as pl
from .basemodel import LightningBaseModel
from .metric import SSCMetrics
from mmdet3d.models import build_model
from .utils import get_inv_map
from mmcv.runner.checkpoint import load_checkpoint


class pl_model(LightningBaseModel):
    def __init__(
        self,
        config):
        super(pl_model, self).__init__(config)

        model_config = config['model']
        self.model = build_model(model_config)
        if 'load_from' in config:
            load_checkpoint(self.model, config['load_from'], map_location='cpu')
        
        self.num_class = config['num_class']
        self.class_names = config['class_names']

        self.train_metrics = SSCMetrics(config['num_class'])
        self.val_metrics = SSCMetrics(config['num_class'])
        self.test_metrics = SSCMetrics(config['num_class'])
        self.save_path = config['save_path']
        self.test_mapping = config['test_mapping']
        self.pretrain = config['pretrain']
        self._flow_fuser_log_interval = 500
        self._flow_fuser_last_mean = None
        self._flow_fuser_last_attn_mean = None
        self._flow_fuser_last_inject_mean = None
    
    def forward(self, data_dict):
        return self.model(data_dict)
    
    def training_step(self, batch, batch_idx):
        output_dict = self.forward(batch)
        loss_dict = output_dict['losses']
        loss = 0
        for key, value in loss_dict.items():
            self.log(
                "train/"+key,
                value.detach(),
                on_epoch=True,
                sync_dist=True)
            loss += value
            
        self.log("train/loss",
            loss.detach(),
            on_epoch=True,
            sync_dist=True)
        
        if not self.pretrain:
            pred = output_dict['pred'].detach().cpu().numpy()
            gt_occ = output_dict['gt_occ'].detach().cpu().numpy()
            
            self.train_metrics.add_batch(pred, gt_occ)

        return loss
    
    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self._flow_fuser_log_interval is None or self._flow_fuser_log_interval <= 0:
            return
        if self.global_step % self._flow_fuser_log_interval != 0:
            return
        if not self.trainer.is_global_zero:
            return
        fuser = getattr(self.model, 'flow_bev_fuser', None)
        if fuser is None:
            return
        weight = None
        if hasattr(fuser, 'fuse') and len(fuser.fuse) > 0:
            weight = fuser.fuse[0].weight
        if weight is None:
            return
        w = weight.detach()
        mean = w.mean().item()
        std = w.std().item()
        max_abs = w.abs().max().item()
        delta = 0.0 if self._flow_fuser_last_mean is None else mean - self._flow_fuser_last_mean
        self._flow_fuser_last_mean = mean
        print(
            f"[FlowBEV] step={self.global_step} mean={mean:.6f} std={std:.6f} "
            f"max_abs={max_abs:.6f} delta_mean={delta:.6f}"
        )
        attn = getattr(fuser, 'attn', None)
        if attn is not None and len(attn) > 0:
            attn_weight = attn[0].weight
            if attn_weight is not None:
                aw = attn_weight.detach()
                a_mean = aw.mean().item()
                a_std = aw.std().item()
                a_max_abs = aw.abs().max().item()
                a_delta = 0.0 if self._flow_fuser_last_attn_mean is None else a_mean - self._flow_fuser_last_attn_mean
                self._flow_fuser_last_attn_mean = a_mean
                print(
                    f"[FlowBEV-attn] step={self.global_step} mean={a_mean:.6f} std={a_std:.6f} "
                    f"max_abs={a_max_abs:.6f} delta_mean={a_delta:.6f}"
                )
        inject = getattr(fuser, 'injection_gate', None)
        if inject is not None:
            iw = inject.weight.detach()
            i_mean = iw.mean().item()
            i_std = iw.std().item()
            i_max_abs = iw.abs().max().item()
            i_delta = 0.0 if self._flow_fuser_last_inject_mean is None else i_mean - self._flow_fuser_last_inject_mean
            self._flow_fuser_last_inject_mean = i_mean
            print(
                f"[FlowBEV-inject] step={self.global_step} mean={i_mean:.6f} std={i_std:.6f} "
                f"max_abs={i_max_abs:.6f} delta_mean={i_delta:.6f}"
            )
    def validation_step(self, batch, batch_idx):
        
        output_dict = self.forward(batch)
        
        if not self.pretrain:
            pred = output_dict['pred'].detach().cpu().numpy()
            gt_occ = output_dict['gt_occ'].detach().cpu().numpy()

            self.val_metrics.add_batch(pred, gt_occ)
    
    def validation_epoch_end(self, outputs):
        metric_list = [("train", self.train_metrics), ("val", self.val_metrics)]
        # metric_list = [("val", self.val_metrics)]
        
        metrics_list = metric_list
        if self.trainer.is_global_zero:
            print('---------------Val----------------')
        for prefix, metric in metrics_list:
            stats = metric.get_stats()

            self.log("{}/mIoU".format(prefix), torch.tensor(stats["iou_ssc_mean"], dtype=torch.float32), sync_dist=True)
            self.log("{}/IoU".format(prefix), torch.tensor(stats["iou"], dtype=torch.float32), sync_dist=True)
            self.log("{}/Precision".format(prefix), torch.tensor(stats["precision"], dtype=torch.float32), sync_dist=True)
            self.log("{}/Recall".format(prefix), torch.tensor(stats["recall"], dtype=torch.float32), sync_dist=True)

            for name, iou in zip(self.class_names, stats['iou_ssc']):
                self.log("{}/IoU_{}".format(prefix,name), torch.tensor(iou, dtype=torch.float32), sync_dist=True)

            metric.reset()
    
    def test_step(self, batch, batch_idx):
        output_dict = self.forward(batch)

        pred = output_dict['pred'].detach().cpu().numpy()
        # gt_occ = None
        gt_occ = output_dict['gt_occ'] if 'gt_occ' in output_dict.keys() else None # for test_submit
        if gt_occ is not None:
            gt_occ = gt_occ.detach().cpu().numpy()
        else:
            gt_occ = None
            
        if self.save_path is not None:
            if self.test_mapping:
                inv_map = get_inv_map()
                output_voxels = inv_map[pred].astype(np.uint16)
            else:
                output_voxels = pred.astype(np.uint16)
            sequence_id = batch['img_metas']['sequence'][0]
            frame_id = batch['img_metas']['frame_id'][0]
            save_folder = "{}/sequences/{}/predictions".format(self.save_path, sequence_id)
            save_file = os.path.join(save_folder, "{}.label".format(frame_id))
            os.makedirs(save_folder, exist_ok=True)
            with open(save_file, 'wb') as f:
                output_voxels.tofile(f)
                print('\n save to {}'.format(save_file))
            
        if gt_occ is not None:
            self.test_metrics.add_batch(pred, gt_occ)
    
    def test_epoch_end(self, outputs):
        metric_list = [("test", self.test_metrics)]
        print('---------------Val----------------')
        metrics_list = metric_list
        for prefix, metric in metrics_list:
            stats = metric.get_stats()
            print('---------------IoU----------------')
            for name, iou in zip(self.class_names, stats['iou_ssc']):
                print(name + ":", iou)

            print('---------------TP----------------')
            for name, tp in zip(self.class_names, stats['tps_ssc']):
                print(name + ":", tp)

            print('---------------FP----------------')
            for name, fp in zip(self.class_names, stats['fps_ssc']):
                print(name + ":", fp)
            
            print('---------------FN----------------')
            for name, fn in zip(self.class_names, stats['fns_ssc']):
                print(name + ":", fn)
            self.log("{}/mIoU".format(prefix), torch.tensor(stats["iou_ssc_mean"], dtype=torch.float32), sync_dist=True)
            self.log("{}/IoU".format(prefix), torch.tensor(stats["iou"], dtype=torch.float32), sync_dist=True)
            self.log("{}/Precision".format(prefix), torch.tensor(stats["precision"], dtype=torch.float32), sync_dist=True)
            self.log("{}/Recall".format(prefix), torch.tensor(stats["recall"], dtype=torch.float32), sync_dist=True)

            for name, iou in zip(self.class_names, stats['iou_ssc']):
                self.log("{}/IoU_{}".format(prefix,name), torch.tensor(iou, dtype=torch.float32), sync_dist=True)
            metric.reset()

    def on_after_backward(self):
        # Debug: periodically print FGFA grad norm to confirm it participates in training
        if self.global_step % 500 != 0:
            return
        if not self.trainer.is_global_zero:
            return
        fgfa = getattr(self.model, "fgfa_adaptive_aggregator", None)
        if fgfa is None:
            return
        for name, p in fgfa.named_parameters():
            if p.grad is not None:
                print(f"[FGFA grad] step={self.global_step} {name} norm={p.grad.norm().item():.6f}")
                break

    def on_train_epoch_end(self):
        """Log FGFA weight stats each epoch to verify it is being updated."""
        fgfa = getattr(self.model, "fgfa_adaptive_aggregator", None)
        if fgfa is None:
            return
        weight = None
        if hasattr(fgfa, "embedding") and hasattr(fgfa.embedding, "net"):
            weight = fgfa.embedding.net[0].weight
        if weight is None:
            return

        # Detach to avoid autograd tracking; keep on the same device for logging.
        w = weight.detach()
        stats = {
            "fgfa/adaptive_w_mean": w.mean(),
            "fgfa/adaptive_w_std": w.std(),
            "fgfa/adaptive_w_maxabs": w.abs().max(),
        }
        for k, v in stats.items():
            self.log(k, v, on_step=False, on_epoch=True, sync_dist=True)

        if self.trainer.is_global_zero:
            mean = stats["fgfa/adaptive_w_mean"].item()
            std = stats["fgfa/adaptive_w_std"].item()
            max_abs = stats["fgfa/adaptive_w_maxabs"].item()
            print(f"[FGFA] epoch {self.current_epoch} adaptive "
                  f"mean={mean:.4f} std={std:.4f} max_abs={max_abs:.4f}")
