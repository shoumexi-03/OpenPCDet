import numpy as np
import torch
import torch.nn as nn

from ...utils.spconv_utils import spconv


class Encoder_Quantization(nn.Module):
    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg

        # 動的に入力チャネル数と出力チャネル数を設定
        in_channels = self.model_cfg.get('IN_CHANNELS', 16)
        self.encoded_channels = int(round(in_channels * model_cfg.BOTTLENECK_RATIO))

        self.enc = spconv.SparseSequential(
            spconv.SubMConv3d(in_channels, self.encoded_channels, kernel_size=1, bias=False, indice_key='ae1'),
        )

    def _get_precision(self):
        # model_cfg と互換的に PRECISION を取得
        prec = None
        try:
            prec = getattr(self.model_cfg, 'PRECISION', None)
        except Exception:
            prec = None
        if prec is None and hasattr(self.model_cfg, 'get'):
            try:
                prec = self.model_cfg.get('PRECISION', None)
            except Exception:
                prec = None
        if prec is None:
            return 'int8'
        return str(prec).lower()

    def _compress_sparse_tensor(self, sparse_tensor):
        # features を numpy 配列として取得
        if isinstance(sparse_tensor.features, torch.Tensor):
            features = sparse_tensor.features.detach().cpu().numpy()
        else:
            features = np.asarray(sparse_tensor.features)

        precision = self._get_precision()

        compressed = {}
        if precision == 'int8':
            features_f32 = features.astype(np.float32)
            max_abs = np.max(np.abs(features_f32))
            if max_abs == 0:
                scale = 1.0
            else:
                scale = float(max_abs / 127.0)
            q = np.round(features_f32 / scale).astype(np.int8)
            compressed.update({
                'precision': 'int8',
                'features_int8': q.tobytes(),
                'features_shape': features_f32.shape,
                'scale': scale,
            })
        elif precision in ('float16', 'fp16', 'f16'):
            f16 = features.astype(np.float16)
            compressed.update({
                'precision': 'float16',
                'features_f16': f16.tobytes(),
                'features_shape': f16.shape,
            })
        else:
            f32 = features.astype(np.float32)
            compressed.update({
                'precision': 'float32',
                'features_f32': f32.tobytes(),
                'features_shape': f32.shape,
            })

        # indices は int32 のバイト列として保存
        if isinstance(sparse_tensor.indices, torch.Tensor):
            indices_np = sparse_tensor.indices.detach().cpu().numpy().astype(np.int32)
        else:
            indices_np = np.asarray(sparse_tensor.indices, dtype=np.int32)

        compressed.update({
            'indices': indices_np.tobytes(),
            'spatial_shape': np.array(sparse_tensor.spatial_shape).astype(np.int32).tolist(),
            'batch_size': int(sparse_tensor.batch_size),
        })

        return compressed

    def forward(self, batch_dict, **kwargs):
        """batch_dict を受け取り、指定されたキーがあれば圧縮して同じキーを上書きします。
        対象キーは固定で 'x_conv1_points_1' と 'x_conv1_points_2' です。
        """
        # print("Encoded channels:", self.encoded_channels)
        target_keys = [
            "x_conv1_points_1", "x_conv1_points_2",
            "x_conv2_points_1", "x_conv2_points_2",
            "x_conv3_points_1", "x_conv3_points_2",
        ]
        for key in target_keys:
            if key in batch_dict:
                # print(f"Encoding and quantizing key: {key}")
                sparse_tensor = batch_dict[key]
                encodered_tensor = self.enc(sparse_tensor)
                # エンコード結果を compression.py と同等に量子化して辞書に変換して上書きする
                compressed = self._compress_sparse_tensor(encodered_tensor)
                batch_dict[key] = compressed
        return batch_dict