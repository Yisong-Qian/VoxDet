import numpy as np


class TemporalChangeMetrics:
    """Streaming raw prediction-change rate for consecutive frames.

    This intentionally reports the directly observable sequence metric rather
    than naming it mSTCV: pose-warped mSTCV requires retaining dense predictions
    and poses across distributed workers.  Lower ``change_rate`` is smoother.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.changed = 0.0
        self.valid = 0.0
        self.previous = {}

    def add_batch(self, prediction, target, sequences, frame_ids):
        prediction = np.asarray(prediction)
        target = np.asarray(target)
        if isinstance(sequences, (str, bytes)):
            sequences = [sequences]
        if isinstance(frame_ids, (str, bytes, int, np.integer)):
            frame_ids = [frame_ids]
        for batch_index in range(prediction.shape[0]):
            sequence = str(sequences[batch_index])
            frame_id = int(frame_ids[batch_index])
            previous = self.previous.get(sequence)
            if previous is not None and frame_id == previous[0] + 1:
                previous_prediction, previous_target = previous[1], previous[2]
                valid = (target[batch_index] != 255) & (previous_target != 255)
                self.changed += float(
                    np.sum(prediction[batch_index][valid] != previous_prediction[valid])
                )
                self.valid += float(np.sum(valid))
            self.previous[sequence] = (
                frame_id,
                np.copy(prediction[batch_index]),
                np.copy(target[batch_index]),
            )

    def state_array(self):
        return np.asarray([self.changed, self.valid], dtype=np.float64)

    @staticmethod
    def stats_from_state_array(state):
        changed, valid = np.asarray(state, dtype=np.float64).tolist()
        return {
            'count': valid,
            'change_rate': changed / valid if valid > 0 else 0.0,
        }


class DepthMetrics:
    """Streaming metric-depth evaluation on a fixed sparse validity mask."""

    STATE_KEYS = (
        'count',
        'abs_rel',
        'sq_rel',
        'sq_error',
        'sq_log_error',
        'delta1',
        'delta2',
        'delta3',
    )

    def __init__(self, min_depth=2.0, max_depth=58.0, distance_ranges=None):
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.distance_ranges = distance_ranges or (
            (2.0, 20.0),
            (20.0, 40.0),
            (40.0, 58.0),
        )
        self.distance_ranges = tuple(
            (float(lower), float(upper)) for lower, upper in self.distance_ranges
        )
        self.reset()

    @staticmethod
    def _empty_state():
        return {
            'count': 0.0,
            'abs_rel': 0.0,
            'sq_rel': 0.0,
            'sq_error': 0.0,
            'sq_log_error': 0.0,
            'delta1': 0.0,
            'delta2': 0.0,
            'delta3': 0.0,
        }

    def reset(self):
        self.overall = self._empty_state()
        self.by_range = {
            self._range_name(lower, upper): self._empty_state()
            for lower, upper in self.distance_ranges
        }

    def state_array(self):
        """Return additive sufficient statistics for distributed reduction."""
        states = [self.overall] + [self.by_range[name] for name in self.by_range]
        return np.asarray(
            [[state[key] for key in self.STATE_KEYS] for state in states],
            dtype=np.float64,
        )

    def stats_from_state_array(self, state_array):
        state_array = np.asarray(state_array, dtype=np.float64)
        expected_shape = (1 + len(self.by_range), len(self.STATE_KEYS))
        if state_array.shape != expected_shape:
            raise ValueError(
                'depth metric state has shape {}, expected {}'.format(
                    state_array.shape, expected_shape
                )
            )
        states = [
            dict(zip(self.STATE_KEYS, values.tolist())) for values in state_array
        ]
        stats = self._finalize(states[0])
        stats['ranges'] = {
            name: self._finalize(states[index + 1])
            for index, name in enumerate(self.by_range)
        }
        return stats

    @staticmethod
    def _range_name(lower, upper):
        return '{}_{}m'.format(int(lower), int(upper))

    @staticmethod
    def _to_numpy(value):
        if hasattr(value, 'detach'):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=np.float64)

    @staticmethod
    def _accumulate(state, prediction, target):
        if target.size == 0:
            return
        error = prediction - target
        abs_error = np.abs(error)
        ratio = np.maximum(prediction / target, target / prediction)
        state['count'] += float(target.size)
        state['abs_rel'] += float(np.sum(abs_error / target))
        state['sq_rel'] += float(np.sum((error ** 2) / target))
        state['sq_error'] += float(np.sum(error ** 2))
        state['sq_log_error'] += float(
            np.sum((np.log(prediction) - np.log(target)) ** 2)
        )
        state['delta1'] += float(np.sum(ratio < 1.25))
        state['delta2'] += float(np.sum(ratio < 1.25 ** 2))
        state['delta3'] += float(np.sum(ratio < 1.25 ** 3))

    def add_batch(self, prediction, target):
        prediction = self._to_numpy(prediction)
        target = self._to_numpy(target)
        if prediction.shape != target.shape:
            raise ValueError(
                'depth prediction and target shapes differ: {} vs {}'.format(
                    prediction.shape, target.shape
                )
            )
        valid = np.isfinite(prediction) & np.isfinite(target)
        valid &= target >= self.min_depth
        valid &= target < self.max_depth
        valid &= prediction > 1e-6
        pred_valid = np.clip(prediction[valid], 1e-6, self.max_depth)
        target_valid = target[valid]
        self._accumulate(self.overall, pred_valid, target_valid)

        for lower, upper in self.distance_ranges:
            range_mask = valid & (target >= lower) & (target < upper)
            range_prediction = np.clip(prediction[range_mask], 1e-6, self.max_depth)
            self._accumulate(
                self.by_range[self._range_name(lower, upper)],
                range_prediction,
                target[range_mask],
            )

    @staticmethod
    def _finalize(state):
        count = state['count']
        if count <= 0:
            return {
                'count': 0.0,
                'abs_rel': 0.0,
                'sq_rel': 0.0,
                'rmse': 0.0,
                'rmse_log': 0.0,
                'delta1': 0.0,
                'delta2': 0.0,
                'delta3': 0.0,
            }
        return {
            'count': count,
            'abs_rel': state['abs_rel'] / count,
            'sq_rel': state['sq_rel'] / count,
            'rmse': np.sqrt(state['sq_error'] / count),
            'rmse_log': np.sqrt(state['sq_log_error'] / count),
            'delta1': state['delta1'] / count,
            'delta2': state['delta2'] / count,
            'delta3': state['delta3'] / count,
        }

    def get_stats(self):
        return self.stats_from_state_array(self.state_array())

class SSCMetrics:
    def __init__(self, n_classes):
        self.n_classes = n_classes
        self.reset()

    def reset(self):
        self.completion_tp = 0
        self.completion_fp = 0
        self.completion_fn = 0
        self.tps = np.zeros(self.n_classes)
        self.fps = np.zeros(self.n_classes)
        self.fns = np.zeros(self.n_classes)

        self.hist_ssc = np.zeros((self.n_classes, self.n_classes))
        self.labeled_ssc = 0
        self.correct_ssc = 0

        self.precision = 0
        self.recall = 0
        self.iou = 0
        self.count = 1e-8
        self.iou_ssc = np.zeros(self.n_classes, dtype=np.float32)
        self.cnt_class = np.zeros(self.n_classes, dtype=np.float32)
    
    def add_batch(self, y_pred, y_true, nonempty=None, nonsurface=None):
        self.count += 1
        mask = y_true != 255
        if nonempty is not None:
            mask = mask & nonempty
        if nonsurface is not None:
            mask = mask & nonsurface
        
        tp, fp, fn = self.get_score_completion(y_pred, y_true, mask)
        
        self.completion_tp += tp
        self.completion_fp += fp
        self.completion_fn += fn

        mask = y_true != 255
        if nonempty is not None:
            mask = mask & nonempty
        tp_sum, fp_sum, fn_sum = self.get_score_semantic_and_completion(
            y_pred, y_true, mask
        )
        self.tps += tp_sum
        self.fps += fp_sum
        self.fns += fn_sum
    
    def get_stats(self):
        if self.completion_tp != 0:
            precision = self.completion_tp / (self.completion_tp + self.completion_fp)
            recall = self.completion_tp / (self.completion_tp + self.completion_fn)
            iou = self.completion_tp / (self.completion_tp + self.completion_fp + self.completion_fn)
        else:
            precision, recall, iou = 0, 0, 0
        
        iou_ssc = self.tps / (self.tps + self.fps + self.fns + 1e-5)

        return {
            "precision": precision,
            "recall": recall,
            "iou": iou,
            "iou_ssc": iou_ssc,
            "tps_ssc": self.tps,
            "fps_ssc": self.fps,
            "fns_ssc": self.fns,
            "iou_ssc_mean": np.mean(iou_ssc[1:]),
        }
        
    def get_score_completion(self, predict, target, nonempty=None):
        predict = np.copy(predict)
        target = np.copy(target)

        """for scene completion, treat the task as two-classes problem, just empty or occupancy"""
        _bs = predict.shape[0]
        # ---- ignore
        predict[target == 255] = 0
        target[target == 255] = 0
        # ---- flatten
        target = target.reshape(_bs, -1)  # (_bs, n)
        predict = predict.reshape(_bs, -1)  # (_bs, _C, n)
        # ---- treat all non-empty object class as one category, set them to label 1
        b_pred = np.zeros(predict.shape)
        b_true = np.zeros(target.shape)
        b_pred[predict > 0] = 1
        b_true[target > 0] = 1
        p, r, iou = 0.0, 0.0, 0.0
        tp_sum, fp_sum, fn_sum = 0, 0, 0
        for idx in range(_bs):
            y_true = b_true[idx, :] # ground truth
            y_pred = b_pred[idx, :]
            if nonempty is not None:
                nonempty_idx = nonempty[idx, :].reshape(-1)
                y_true = y_true[nonempty_idx == 1]
                y_pred = y_pred[nonempty_idx == 1]
            
            tp = np.array(np.where(np.logical_and(y_true == 1, y_pred == 1))).size
            fp = np.array(np.where(np.logical_and(y_true != 1, y_pred == 1))).size
            fn = np.array(np.where(np.logical_and(y_true == 1, y_pred != 1))).size

            tp_sum += tp
            fp_sum += fp
            fn_sum += fn
        
        return tp_sum, fp_sum, fn_sum
    
    def get_score_semantic_and_completion(self, predict, target, nonempty=None):
        target = np.copy(target)
        predict = np.copy(predict)
        _bs = predict.shape[0]
        _C = self.n_classes

        # ---- ignore
        predict[target == 255] = 0
        target[target == 255] = 0
        # ---- flatten
        target = target.reshape(_bs, -1)  # (_bs, n)
        predict = predict.reshape(_bs, -1)  # (_bs, n)

        cnt_class = np.zeros(_C, dtype=np.int32)  # count for each class
        iou_sum = np.zeros(_C, dtype=np.float32)  # sum of iou for each class
        tp_sum = np.zeros(_C, dtype=np.int32)  # tp
        fp_sum = np.zeros(_C, dtype=np.int32)  # fp
        fn_sum = np.zeros(_C, dtype=np.int32)  # fn

        for idx in range(_bs):
            y_true = target[idx, :]
            y_pred = predict[idx, :]

            if nonempty is not None:
                nonempty_idx = nonempty[idx, :].reshape(-1)
                y_pred = y_pred[np.where(np.logical_and(nonempty_idx == 1, y_true != 255))]
                y_true = y_true[np.where(np.logical_and(nonempty_idx == 1, y_true != 255))]
            
            for j in range(_C):
                tp = np.array(np.where(np.logical_and(y_true == j, y_pred == j))).size
                fp = np.array(np.where(np.logical_and(y_true != j, y_pred == j))).size
                fn = np.array(np.where(np.logical_and(y_true == j, y_pred != j))).size

                tp_sum[j] += tp
                fp_sum[j] += fp
                fn_sum[j] += fn
        
        return tp_sum, fp_sum, fn_sum