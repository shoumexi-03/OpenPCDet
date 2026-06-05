import numpy as np
import torch
import torch.nn as nn

from ...utils.spconv_utils import spconv


class Compression(nn.Module):
    """SparseConvTensor を受け取り、指定精度で圧縮するクラス。

    model_cfg.PRECISION の値に応じて動作:
      - 'int8' (デフォルト): 対称スケールで int8 に量子化し bytes とメタデータを格納
      - 'float16' or 'fp16': features を float16 に変換して bytes とメタデータを格納

    forward(batch_dict) は対象キー（'x_conv1_points_1','x_conv1_points_2'）があれば
    それらを圧縮した辞書で上書きします。
    """
    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg

    def _get_precision(self):
        # model_cfg から PRECISION を取得する互換的な方法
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
        """内部ヘルパー: 単一の spconv.SparseConvTensor を圧縮して dict を返す。"""
        # features を numpy 配列として取得
        if isinstance(sparse_tensor.features, torch.Tensor):
            features = sparse_tensor.features.detach().cpu().numpy()
        else:
            features = np.asarray(sparse_tensor.features)

        precision = self._get_precision()

        compressed = {}
        # int8 の場合は対称量子化と scale を保存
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
        # float16 の場合はそのまま float16 バイト列として保存
        elif precision in ('float16', 'fp16', 'f16'):
            f16 = features.astype(np.float16)
            compressed.update({
                'precision': 'float16',
                'features_f16': f16.tobytes(),
                'features_shape': f16.shape,
            })
        else:
            # 未知の precision の場合は安全のため float32 を生のバイトで保存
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
        存在しなければ無視します。
        """
        target_keys = ["x_conv1_points_1", "x_conv1_points_2"]
        for key in target_keys:
            if key in batch_dict:
                sparse_tensor = batch_dict[key]
                compressed = self._compress_sparse_tensor(sparse_tensor)
                batch_dict[key] = compressed
        return batch_dict

    def compress_batch_dict(self, batch_dict, keys):
        """指定された keys に対して存在すれば圧縮して同じキーに上書きする。"""
        for key in keys:
            if key in batch_dict:
                batch_dict[key] = self._compress_sparse_tensor(batch_dict[key])
        return batch_dict


class Decompression(nn.Module):
    """Compressed dict を受け取り SparseConvTensor を復元するクラス。

    forward(batch_dict) は内部で precision を参照して復元します。
    """
    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg

    def _determine_device(self, batch_dict):
        device = None
        try:
            p = next(self.parameters())
            device = p.device
        except StopIteration:
            device = None

        if device is None:
            for v in batch_dict.values():
                if hasattr(v, 'indices') and isinstance(getattr(v, 'indices'), torch.Tensor):
                    device = v.indices.device
                    break

        if device is None:
            device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

        return device

    def _decompress_dict(self, compressed_dict, device=None):
        """内部ヘルパー: 単一の圧縮辞書を spconv.SparseConvTensor に復元して返す。

        compressed_dict 内の 'precision' に基づき features を復元します。
        """
        # 互換性: precision がなければ features_int8 の存在で判断
        precision = compressed_dict.get('precision', None)
        if precision is None:
            if 'features_int8' in compressed_dict:
                precision = 'int8'
            elif 'features_f16' in compressed_dict:
                precision = 'float16'
            elif 'features_f32' in compressed_dict:
                precision = 'float32'
            else:
                precision = 'int8'

        if precision == 'int8':
            features_shape = tuple(compressed_dict['features_shape']) if 'features_shape' in compressed_dict else None
            q = np.frombuffer(compressed_dict['features_int8'], dtype=np.int8)
            if features_shape is not None:
                q = q.reshape(features_shape)
            scale = float(compressed_dict.get('scale', 1.0))
            features = (q.astype(np.float32)) * scale
        elif precision in ('float16', 'fp16', 'f16'):
            features_shape = tuple(compressed_dict['features_shape']) if 'features_shape' in compressed_dict else None
            f16 = np.frombuffer(compressed_dict['features_f16'], dtype=np.float16)
            if features_shape is not None:
                f16 = f16.reshape(features_shape)
            features = f16.astype(np.float32)
        elif precision == 'float32':
            features_shape = tuple(compressed_dict['features_shape']) if 'features_shape' in compressed_dict else None
            f32 = np.frombuffer(compressed_dict['features_f32'], dtype=np.float32)
            if features_shape is not None:
                f32 = f32.reshape(features_shape)
            features = f32
        else:
            # 不明な precision の場合は例外を投げずにデフォルト復元
            features_shape = tuple(compressed_dict.get('features_shape', (0,)))
            features = np.zeros(features_shape, dtype=np.float32)

        indices = torch.tensor(np.frombuffer(compressed_dict['indices'], dtype=np.int32).reshape(-1, 4))
        if device is not None:
            indices = indices.to(device)

        spatial_shape = np.array(compressed_dict['spatial_shape'], dtype=np.int32)
        batch_size = compressed_dict['batch_size']

        return spconv.SparseConvTensor(features, indices, spatial_shape, batch_size)

    def forward(self, batch_dict, **kwargs):
        """batch_dict を受け取り、同じキーに格納された圧縮辞書を検出して復元し上書きする。"""
        device = self._determine_device(batch_dict)

        target_keys = [
            "x_conv1_points_1", "x_conv1_points_2",
            "x_conv2_points_1", "x_conv2_points_2",
            "x_conv3_points_1", "x_conv3_points_2",
        ]
        for key in target_keys:
            if key in batch_dict:
                # print(f"Decompressing key: {key}")
                val = batch_dict[key]
                if isinstance(val, dict) and ('features_int8' in val or 'features_f16' in val or 'features_f32' in val):
                    batch_dict[key] = self._decompress_dict(val, device=device)
                    # print(f"Decompressed key: {key}, features.shape: {batch_dict[key].features.shape}")
        return batch_dict

    def decompress_batch_dict(self, batch_dict, keys):
        """指定された keys に対して存在すれば圧縮辞書を復元して同じキーに上書きする。"""
        device = self._determine_device(batch_dict)

        for key in keys:
            if key in batch_dict:
                val = batch_dict[key]
                if isinstance(val, dict) and ('features_int8' in val or 'features_f16' in val or 'features_f32' in val):
                    batch_dict[key] = self._decompress_dict(val, device=device)
        return batch_dict
