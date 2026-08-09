import os
import torch
import torch.distributed as dist
import numpy as np
import pytorch_lightning as pl
from .basemodel import LightningBaseModel
from .metric import DepthMetrics, SSCMetrics, TemporalChangeMetrics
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
        self.region_metric_names = (
            'current_visible',
            'history_visible_current_hidden',
            'current_occluded_history_visible',
            'current_out_of_view_history_visible',
            'current_out_of_view',
            'current_unobserved',
            'static_classes',
            'dynamic_classes',
        )
        self.val_region_metrics = {
            name: SSCMetrics(config['num_class']) for name in self.region_metric_names
        }
        self.test_region_metrics = {
            name: SSCMetrics(config['num_class']) for name in self.region_metric_names
        }
        self._val_regions_seen = False
        self._test_regions_seen = False
        self.val_temporal_metrics = TemporalChangeMetrics()
        self.test_temporal_metrics = TemporalChangeMetrics()
        self.efficiency_state = {
            'val': np.zeros(5, dtype=np.float64),
            'test': np.zeros(5, dtype=np.float64),
        }
        temporal_cfg = model_config.get('temporal_fusion', {})
        self.dynamic_class_ids = tuple(
            int(value) for value in temporal_cfg.get(
                'dynamic_class_ids', (1, 2, 3, 4, 5, 6, 7, 8)
            )
        )
        depth_metrics_cfg = model_config.get('depth_metrics', {})
        self.depth_metrics_enabled = bool(depth_metrics_cfg.get('enabled', False))
        self.depth_metric_target_source = depth_metrics_cfg.get('target_source', 'unspecified')
        self.val_depth_metrics = {}
        self.test_depth_metrics = {}
        if self.depth_metrics_enabled:
            metric_kwargs = dict(
                min_depth=depth_metrics_cfg.get('min_depth', 2.0),
                max_depth=depth_metrics_cfg.get('max_depth', 58.0),
                distance_ranges=depth_metrics_cfg.get(
                    'distance_ranges', ((2.0, 20.0), (20.0, 40.0), (40.0, 58.0))
                ),
            )
            self.val_depth_metrics = {
                'mono': DepthMetrics(**metric_kwargs),
                'fused': DepthMetrics(**metric_kwargs),
            }
            self.test_depth_metrics = {
                'mono': DepthMetrics(**metric_kwargs),
                'fused': DepthMetrics(**metric_kwargs),
            }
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
            self._val_regions_seen |= self._add_region_batch(
                output_dict, pred, gt_occ, self.val_region_metrics
            )
            self._add_temporal_change_batch(
                batch, pred, gt_occ, self.val_temporal_metrics
            )
        self._add_depth_batch(output_dict, self.val_depth_metrics)
        self._add_efficiency_batch('val', output_dict)

    def _add_region_batch(self, output_dict, pred, gt_occ, metric_group):
        region_masks = output_dict.get('region_masks')
        if region_masks is None:
            return False
        for name in (
            'current_visible',
            'history_visible_current_hidden',
            'current_occluded_history_visible',
            'current_out_of_view_history_visible',
            'current_out_of_view',
            'current_unobserved',
        ):
            mask = region_masks.get(name)
            if mask is not None:
                if hasattr(mask, 'detach'):
                    mask = mask.detach().cpu().numpy()
                metric_group[name].add_batch(pred, gt_occ, nonempty=mask.astype(bool))
        dynamic = np.isin(gt_occ, self.dynamic_class_ids)
        static = (gt_occ != 255) & (~dynamic)
        metric_group['dynamic_classes'].add_batch(
            pred, gt_occ, nonempty=dynamic
        )
        metric_group['static_classes'].add_batch(
            pred, gt_occ, nonempty=static
        )
        return True

    @staticmethod
    def _add_temporal_change_batch(batch, pred, gt_occ, metric):
        meta = batch.get('img_metas', {})
        sequences = meta.get('sequence') if isinstance(meta, dict) else None
        frame_ids = meta.get('frame_id') if isinstance(meta, dict) else None
        if sequences is None or frame_ids is None:
            return
        metric.add_batch(pred, gt_occ, sequences, frame_ids)

    def _log_region_metrics(self, prefix, metric_group, seen):
        if not seen:
            return
        for region_name, metric in metric_group.items():
            stats = metric.get_stats()
            self.log(
                '{}/region_{}_mIoU'.format(prefix, region_name),
                torch.tensor(stats['iou_ssc_mean'], dtype=torch.float32),
                sync_dist=True,
            )
            self.log(
                '{}/region_{}_IoU'.format(prefix, region_name),
                torch.tensor(stats['iou'], dtype=torch.float32),
                sync_dist=True,
            )
            metric.reset()

    def _log_temporal_change_metrics(self, prefix, metric):
        state = torch.as_tensor(
            metric.state_array(),
            dtype=torch.float64,
            device=next(self.parameters()).device,
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(state, op=dist.ReduceOp.SUM)
        stats = metric.stats_from_state_array(state.detach().cpu().numpy())
        if stats['count'] > 0:
            self.log(
                '{}/temporal_prediction_change_rate'.format(prefix),
                torch.tensor(stats['change_rate'], dtype=torch.float32),
                sync_dist=False,
            )
        metric.reset()

    def _add_efficiency_batch(self, prefix, output_dict):
        efficiency = output_dict.get('temporal_efficiency')
        if efficiency is None:
            return
        state = self.efficiency_state[prefix]
        state[0] += float(efficiency.get('inference_seconds', 0.0))
        state[1] += float(efficiency.get('gmflow_seconds', 0.0))
        state[2] += 1.0
        state[3] = max(state[3], float(efficiency.get('history_cache_bytes', 0.0)))
        state[4] = max(state[4], float(efficiency.get('max_memory_bytes', 0.0)))

    def _log_efficiency_metrics(self, prefix):
        state = self.efficiency_state[prefix]
        # SSC evaluation uses batch size one by default; count forward calls
        # through the temporal metric's samples when profiling is requested.
        if state[2] <= 0:
            return
        values = torch.as_tensor(
            state, dtype=torch.float64, device=next(self.parameters()).device
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(values[:3], op=dist.ReduceOp.SUM)
            dist.all_reduce(values[3:], op=dist.ReduceOp.MAX)
        sample_count = max(values[2].item(), 1.0)
        self.log(
            '{}/inference_latency_ms'.format(prefix),
            torch.tensor(values[0].item() * 1000.0 / sample_count),
            sync_dist=False,
        )
        self.log(
            '{}/gmflow_latency_ms'.format(prefix),
            torch.tensor(values[1].item() * 1000.0 / sample_count),
            sync_dist=False,
        )
        self.log(
            '{}/history_cache_mb'.format(prefix),
            torch.tensor(values[3].item() / (1024.0 ** 2)),
            sync_dist=False,
        )
        self.log(
            '{}/peak_memory_mb'.format(prefix),
            torch.tensor(values[4].item() / (1024.0 ** 2)),
            sync_dist=False,
        )
        self.efficiency_state[prefix].fill(0.0)

    def _add_depth_batch(self, output_dict, metric_group):
        if not self.depth_metrics_enabled or 'depth_metrics' not in output_dict:
            return
        depth_output = output_dict['depth_metrics']
        target = depth_output.get('target')
        if target is None:
            return
        for branch, metric in metric_group.items():
            prediction = depth_output.get(branch)
            if prediction is not None:
                metric.add_batch(prediction, target)

    def _log_depth_metrics(self, prefix, metric_group):
        metric_device = next(self.parameters()).device
        for branch, metric in metric_group.items():
            state = torch.as_tensor(
                metric.state_array(), dtype=torch.float64, device=metric_device
            )
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(state, op=dist.ReduceOp.SUM)
            stats = metric.stats_from_state_array(state.detach().cpu().numpy())
            if stats['count'] <= 0:
                raise RuntimeError(
                    '{} {} depth metric has zero valid {} targets'.format(
                        prefix, branch, self.depth_metric_target_source
                    )
                )
            self.log(
                '{}/depth_{}_valid_count'.format(prefix, branch),
                torch.tensor(stats['count'], dtype=torch.float32),
                sync_dist=False,
            )
            for name in ('abs_rel', 'sq_rel', 'rmse', 'rmse_log', 'delta1', 'delta2', 'delta3'):
                self.log(
                    '{}/depth_{}_{}'.format(prefix, branch, name),
                    torch.tensor(stats[name], dtype=torch.float32),
                    sync_dist=False,
                )
            for range_name, range_stats in stats['ranges'].items():
                if range_stats['count'] <= 0:
                    raise RuntimeError(
                        '{} {} depth metric has zero valid targets in {}'.format(
                            prefix, branch, range_name
                        )
                    )
                self.log(
                    '{}/depth_{}_{}_valid_count'.format(prefix, branch, range_name),
                    torch.tensor(range_stats['count'], dtype=torch.float32),
                    sync_dist=False,
                )
                for name in ('abs_rel', 'rmse', 'delta1'):
                    self.log(
                        '{}/depth_{}_{}_{}'.format(prefix, branch, range_name, name),
                        torch.tensor(range_stats[name], dtype=torch.float32),
                        sync_dist=False,
                    )
            metric.reset()
    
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
        if self.depth_metrics_enabled:
            self._log_depth_metrics('val', self.val_depth_metrics)
        self._log_region_metrics(
            'val', self.val_region_metrics, self._val_regions_seen
        )
        self._log_temporal_change_metrics('val', self.val_temporal_metrics)
        self._log_efficiency_metrics('val')
        self._val_regions_seen = False
    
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
            self._test_regions_seen |= self._add_region_batch(
                output_dict, pred, gt_occ, self.test_region_metrics
            )
            self._add_temporal_change_batch(
                batch, pred, gt_occ, self.test_temporal_metrics
            )
        self._add_depth_batch(output_dict, self.test_depth_metrics)
        self._add_efficiency_batch('test', output_dict)
    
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
        if self.depth_metrics_enabled:
            self._log_depth_metrics('test', self.test_depth_metrics)
        self._log_region_metrics(
            'test', self.test_region_metrics, self._test_regions_seen
        )
        self._log_temporal_change_metrics('test', self.test_temporal_metrics)
        self._log_efficiency_metrics('test')
        self._test_regions_seen = False

    def on_after_backward(self):
        # Debug: periodically print FGFA grad norm to confirm it participates in training
        if self.global_step % 500 != 0:
            return
        if not self.trainer.is_global_zero:
            return
        for module_name in ('temporal_fuser_2d', 'temporal_fuser_3d'):
            temporal_fuser = getattr(self.model, module_name, None)
            if temporal_fuser is None:
                continue
            gate = getattr(temporal_fuser, 'residual_gate', None)
            if gate is not None and gate.grad is not None:
                print(
                    '[Temporal grad] step={} {} gate={:.6f} grad={:.6f}'.format(
                        self.global_step,
                        module_name,
                        gate.detach().item(),
                        gate.grad.detach().item(),
                    )
                )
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
