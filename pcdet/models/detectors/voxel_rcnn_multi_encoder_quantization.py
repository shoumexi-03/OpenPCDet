import time
import pickle
import numpy as np
import msgpack
import zlib
import torch
import os
import socket
from concurrent.futures import ThreadPoolExecutor
import struct

from ...utils.spconv_utils import replace_feature, spconv

from .sparseconv_pb2 import SparseConvTensorProto

from .detector3d_template import Detector3DTemplate

key_candidates = [
    "x_conv3_points_1", "x_conv3_points_2",
    "x_conv2_points_1", "x_conv2_points_2",
    "x_conv1_points_1", "x_conv1_points_2",
]
elements = ["x_conv1", "batch_size"]

chunk_size = 1024 * 1024

# エッジ側でデータサイズ計測を行うかどうか (1=計測する, 0=計測しない)
EDGE_MEASURE_DATA_SIZE = 0

class VoxelRCNN_Multi_Encoder_Quantization(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()
        # in-process 実行時に最後に計測された per-edge データサイズ情報を保持
        self._last_data_size_info = None

    def forward(self, batch_dict):
        for i, cur_module in enumerate(self.module_list):
            batch_dict = cur_module(batch_dict)

        # # 最初の5つのモジュールを実行（エッジ側処理を模擬）
        # for i, cur_module in enumerate(self.module_list):
        #     if i < 5:
        #         batch_dict = cur_module(batch_dict)
        #     else:
        #         break

        # # 送信可能なキーをすべて集める（複数エッジ対応）
        # present_keys = [k for k in key_candidates if k in batch_dict]
        # if not present_keys:
        #     # 送信するデータがなければ通常のパイプラインを継続
        #     for cur_module in self.module_list[5:]:
        #         batch_dict = cur_module(batch_dict)
        # else:
        #     # 各エッジ（キー）ごとにシリアライズ→模擬送信→受信復元を行う
        #     per_edge_info = {}
        #     reconstructed_map = {}

        #     for key in present_keys:
        #         send_data = batch_dict[key]


        #         #featuresのshape
        #         try:
        #             if isinstance(send_data, dict):
        #                 fs = send_data.get('features_shape', None)
        #                 print(f"[DEBUG-SHAPE] features_shape (dict): {fs}")
        #             else:
        #                 f = getattr(send_data, 'features', None)
        #                 if f is None:
        #                     print("[DEBUG-SHAPE] features: None")
        #                 else:
        #                     shape = getattr(f, 'shape', None)
        #                     if shape is None:
        #                         try:
        #                             shape = f.cpu().numpy().shape
        #                         except Exception:
        #                             shape = None
        #                     print(f"[DEBUG-SHAPE] features shape: {shape}")
        #         except Exception as e:
        #             print(f"[DEBUG-SHAPE] 取得エラー: {e}")

        #         # ====== デバッグ出力: send_data の構成を表示 ======
        #         if False:
        #             try:
        #                 print(f"[DEBUG] キー: {key}")
        #                 print(f"[DEBUG] send_data の型: {type(send_data)}")

        #                 # dict として渡される場合の詳細表示
        #                 if isinstance(send_data, dict):
        #                     try:
        #                         keys = list(send_data.keys())
        #                         print(f"[DEBUG] send_data keys: {keys}")
        #                         for subk, subv in send_data.items():
        #                             print(f"[DEBUG]  - key: {subk}  type: {type(subv)}")
        #                             # torch.Tensor
        #                             if isinstance(subv, torch.Tensor):
        #                                 try:
        #                                     print(f"    shape: {getattr(subv, 'shape', None)}")
        #                                     print(f"    dtype: {getattr(subv, 'dtype', None)}")
        #                                     print(f"    device: {getattr(subv, 'device', None)}")
        #                                     try:
        #                                         nbytes = subv.cpu().numpy().nbytes
        #                                         print(f"    nbytes (est): {nbytes}")
        #                                     except Exception:
        #                                         pass
        #                                     try:
        #                                         sample = subv.cpu().numpy().ravel()[:12]
        #                                         print(f"    sample (first up to 12 elems): {sample}")
        #                                     except Exception:
        #                                         pass
        #                                 except Exception as e:
        #                                     print(f"    tensor 読み取りエラー: {e}")
        #                             # numpy array
        #                             elif isinstance(subv, np.ndarray):
        #                                 try:
        #                                     print(f"    shape: {getattr(subv, 'shape', None)}")
        #                                     print(f"    dtype: {getattr(subv, 'dtype', None)}")
        #                                     try:
        #                                         print(f"    nbytes: {subv.nbytes}")
        #                                     except Exception:
        #                                         pass
        #                                     try:
        #                                         sample = subv.ravel()[:12]
        #                                         print(f"    sample (first up to 12 elems): {sample}")
        #                                     except Exception:
        #                                         pass
        #                                 except Exception as e:
        #                                     print(f"    numpy 読み取りエラー: {e}")
        #                             # bytes-like
        #                             elif isinstance(subv, (bytes, bytearray)):
        #                                 try:
        #                                     print(f"    bytes length: {len(subv)}")
        #                                     preview = subv[:64]
        #                                     print(f"    bytes preview (hex, first 64 bytes): {preview.hex()}")
        #                                 except Exception as e:
        #                                     print(f"    bytes 読み取りエラー: {e}")
        #                             # simple scalar
        #                             elif isinstance(subv, (int, float, str, bool)):
        #                                 print(f"    value: {subv}")
        #                             else:
        #                                 # その他のオブジェクトは repr の先頭を表示
        #                                 try:
        #                                     r = repr(subv)
        #                                     print(f"    repr (truncated): {r[:200]}")
        #                                 except Exception:
        #                                     pass
        #                     except Exception as e:
        #                         print(f"[DEBUG] send_data dict の内部出力で例外: {e}")

        #                 # 既存のオブジェクト属性ベースのデバッグ（従来のケース向け）
        #                 if not isinstance(send_data, dict):
        #                     if hasattr(send_data, 'features'):
        #                         f = send_data.features
        #                         try:
        #                             print(f"[DEBUG] features shape: {getattr(f, 'shape', None)}")
        #                             print(f"[DEBUG] features dtype: {getattr(f, 'dtype', None)}")
        #                             print(f"[DEBUG] features device: {getattr(f, 'device', None)}")
        #                             # numpy array or torch tensor
        #                             if hasattr(f, 'nbytes'):
        #                                 print(f"[DEBUG] features nbytes: {f.nbytes}")
        #                             else:
        #                                 try:
        #                                     print(f"[DEBUG] features nbytes (est): {f.cpu().numpy().nbytes}")
        #                                 except Exception:
        #                                     pass
        #                             # サンプル表示（上位3行）
        #                             try:
        #                                 sample = f.cpu().numpy()[:3]
        #                                 print(f"[DEBUG] features sample (first 3 rows): {sample}")
        #                             except Exception:
        #                                 pass
        #                         except Exception as e:
        #                             print(f"[DEBUG] features 読み取りエラー: {e}")

        #                     if hasattr(send_data, 'indices'):
        #                         idx = send_data.indices
        #                         try:
        #                             print(f"[DEBUG] indices shape: {getattr(idx, 'shape', None)}")
        #                             print(f"[DEBUG] indices dtype: {getattr(idx, 'dtype', None)}")
        #                             if hasattr(idx, 'nbytes'):
        #                                 print(f"[DEBUG] indices nbytes: {idx.nbytes}")
        #                             else:
        #                                 try:
        #                                     print(f"[DEBUG] indices nbytes (est): {idx.cpu().numpy().nbytes}")
        #                                 except Exception:
        #                                     pass
        #                             try:
        #                                 sample_idx = idx.cpu().numpy()[:6]
        #                                 print(f"[DEBUG] indices sample (first 6 rows): {sample_idx}")
        #                             except Exception:
        #                                 pass
        #                         except Exception as e:
        #                             print(f"[DEBUG] indices 読み取りエラー: {e}")

        #                     # spatial_shape, batch_size
        #                     try:
        #                         print(f"[DEBUG] spatial_shape: {getattr(send_data, 'spatial_shape', None)}")
        #                     except Exception:
        #                         pass
        #                     try:
        #                         print(f"[DEBUG] batch_size: {getattr(send_data, 'batch_size', None)}")
        #                     except Exception:
        #                         pass

        #                     # その他の属性一覧（簡易）
        #                     try:
        #                         attrs = [a for a in dir(send_data) if not a.startswith('__')][:40]
        #                         print(f"[DEBUG] send_data attributes (sample): {attrs}")
        #                     except Exception:
        #                         pass

        #             except Exception as e:
        #                 print(f"[DEBUG] send_data デバッグ出力で例外: {e}")
        #         # ====== デバッグ出力 終了 ======

        #         # シリアライズ計測
        #         send_prepare_start_time = time.perf_counter()

        #         # dict（圧縮データ）の場合は CompressedSparseConvTensor を使ってシリアライズ
        #         if isinstance(send_data, dict):
        #             from .compressed_sparseconv_pb2 import CompressedSparseConvTensor

        #             comp_msg = CompressedSparseConvTensor(
        #                 precision=str(send_data.get('precision', '')),
        #                 features_int8=send_data.get('features_int8', b''),
        #                 features_f16=send_data.get('features_f16', b''),
        #                 features_f32=send_data.get('features_f32', b''),
        #                 features_shape=list(send_data.get('features_shape', [])),
        #                 scale=float(send_data.get('scale', 1.0)) if ('scale' in send_data) else 0.0,
        #                 indices=send_data.get('indices', b''),
        #                 spatial_shape=list(send_data.get('spatial_shape', [])),
        #                 batch_size=int(send_data.get('batch_size', 1))
        #             )
        #             pb_data = comp_msg.SerializeToString()
        #         else:
        #             # 既存ケース: spconv.SparseConvTensor オブジェクトを期待
        #             pb_data = SparseConvTensorProto(
        #                 features=send_data.features.cpu().numpy().astype(np.float32).tobytes(),
        #                 indices=send_data.indices.cpu().numpy().astype(np.int32).tobytes(),
        #                 shape=np.array(send_data.spatial_shape).astype(np.int32).tolist(),
        #                 batch_size=int(send_data.batch_size)
        #             ).SerializeToString()

        #         send_prepare_end_time = time.perf_counter()

        #         # データサイズ・チャンク数（エッジ側での計測をフラグで制御）
        #         if EDGE_MEASURE_DATA_SIZE:
        #             data_size = len(pb_data)
        #             total_chunks = (data_size + chunk_size - 1) // chunk_size
        #         else:
        #             data_size = 0
        #             total_chunks = 0

        #         # 送信データ内訳（features / indices / その他）を計算（フラグ無効なら 0 で埋める）
        #         features_bytes = 0
        #         indices_bytes = 0
        #         other_bytes = 0
        #         if EDGE_MEASURE_DATA_SIZE:
        #             try:
        #                 if isinstance(send_data, dict):
        #                     # dict から直接バイト列長を取得
        #                     if send_data.get('features_int8') is not None:
        #                         features_bytes = len(send_data.get('features_int8'))
        #                     elif send_data.get('features_f16') is not None:
        #                         features_bytes = len(send_data.get('features_f16'))
        #                     elif send_data.get('features_f32') is not None:
        #                         features_bytes = len(send_data.get('features_f32'))
        #                     indices_bytes = len(send_data.get('indices', b'')) if send_data.get('indices') is not None else 0
        #                     # proto 上のその他部分は差し引きで求める
        #                     other_bytes = max(0, data_size - (features_bytes + indices_bytes))
        #                 else:
        #                     # 非 dict ケース: 元データから推定
        #                     try:
        #                         feat_bytes = send_data.features.cpu().numpy().astype(np.float32).tobytes()
        #                         features_bytes = len(feat_bytes)
        #                     except Exception:
        #                         features_bytes = 0
        #                     try:
        #                         idx_bytes = send_data.indices.cpu().numpy().astype(np.int32).tobytes()
        #                         indices_bytes = len(idx_bytes)
        #                     except Exception:
        #                         indices_bytes = 0
        #                     other_bytes = max(0, data_size - (features_bytes + indices_bytes))
        #             except Exception:
        #                 features_bytes = 0
        #                 indices_bytes = 0
        #                 other_bytes = data_size
        #         else:
        #             features_bytes = 0
        #             indices_bytes = 0
        #             other_bytes = 0

        #         # --- 追加: エッジ側詳細デバッグ出力（送信前） ---
        #         try:
        #             # この分岐は main のローカル実行パス向け。client_socket は存在しないためローカル情報を使う
        #             conn_info = "local_execution"

        #             # features サンプル取得
        #             feat_sample = []
        #             feat_shape = None
        #             feat_dtype = None
        #             if isinstance(send_data, dict):
        #                 try:
        #                     if send_data.get('features_f32'):
        #                         arr = np.frombuffer(send_data.get('features_f32'), dtype=np.float32)
        #                         features_shape = tuple(send_data.get('features_shape')) if send_data.get('features_shape') else None
        #                         if features_shape is not None:
        #                             arr = arr.reshape(features_shape)
        #                         feat_shape = arr.shape
        #                         feat_dtype = 'float32'
        #                         feat_sample = arr.ravel()[:min(12, arr.size)].tolist()
        #                     elif send_data.get('features_f16'):
        #                         arr = np.frombuffer(send_data.get('features_f16'), dtype=np.float16).astype(np.float32)
        #                         features_shape = tuple(send_data.get('features_shape')) if send_data.get('features_shape') else None
        #                         if features_shape is not None:
        #                             arr = arr.reshape(features_shape)
        #                         feat_shape = arr.shape
        #                         feat_dtype = 'float16'
        #                         feat_sample = arr.ravel()[:min(12, arr.size)].tolist()
        #                     elif send_data.get('features_int8'):
        #                         q = np.frombuffer(send_data.get('features_int8'), dtype=np.int8).astype(np.float32)
        #                         features_shape = tuple(send_data.get('features_shape')) if send_data.get('features_shape') else None
        #                         if features_shape is not None:
        #                             q = q.reshape(features_shape)
        #                         feat_shape = q.shape
        #                         feat_dtype = 'int8'
        #                         feat_sample = q.ravel()[:min(12, q.size)].tolist()
        #                 except Exception:
        #                     pass
        #             else:
        #                 try:
        #                     f_np = send_data.features.cpu().numpy()
        #                     feat_shape = f_np.shape
        #                     try:
        #                         feat_dtype = str(send_data.features.dtype)
        #                     except Exception:
        #                         feat_dtype = str(f_np.dtype)
        #                     feat_sample = f_np.ravel()[:min(12, f_np.size)].tolist()
        #                 except Exception:
        #                     pass

        #             # indices サンプル取得
        #             idx_sample = []
        #             idx_shape = None
        #             if isinstance(send_data, dict):
        #                 try:
        #                     idx_bytes = send_data.get('indices', b'')
        #                     if idx_bytes:
        #                         idx_arr = np.frombuffer(idx_bytes, dtype=np.int32)
        #                         if idx_arr.size > 0:
        #                             try:
        #                                 idx_arr = idx_arr.reshape(-1, 4)
        #                                 idx_shape = idx_arr.shape
        #                                 idx_sample = idx_arr[:min(6, idx_arr.shape[0]), :].tolist()
        #                             except Exception:
        #                                 idx_shape = (idx_arr.size,)
        #                                 idx_sample = idx_arr.ravel()[:min(12, idx_arr.size)].tolist()
        #                 except Exception:
        #                     pass
        #             else:
        #                 try:
        #                     idx_np = send_data.indices.cpu().numpy()
        #                     idx_shape = idx_np.shape
        #                     idx_sample = idx_np[:min(6, idx_np.shape[0]), :].tolist()
        #                 except Exception:
        #                     pass

        #             try:
        #                 sp = send_data.get('spatial_shape') if isinstance(send_data, dict) else getattr(send_data, 'spatial_shape', None)
        #             except Exception:
        #                 sp = None
        #             try:
        #                 bs = send_data.get('batch_size') if isinstance(send_data, dict) else getattr(send_data, 'batch_size', None)
        #             except Exception:
        #                 bs = None

        #             print(f"[DEBUG-SEND] {conn_info} total_len={data_size} chunks={(data_size + chunk_size - 1) // chunk_size if data_size>0 else 0} features_bytes={features_bytes} indices_bytes={indices_bytes} other_bytes={other_bytes}")
        #             print(f"[DEBUG-SEND] features.shape={feat_shape} dtype={feat_dtype} sample={feat_sample}")
        #             print(f"[DEBUG-SEND] indices.shape={idx_shape} sample={idx_sample}")
        #             print(f"[DEBUG-SEND] spatial_shape={sp} batch_size={bs}")
        #         except Exception:
        #             pass
        #         # --- 追加ここまで ---

        #         # 送信（模擬）計測
        #         # シリアライズ終了時刻を送信開始として扱い、計測のズレを防ぐ
        #         for chunk_index in range(total_chunks):
        #             start = chunk_index * chunk_size
        #             end = (chunk_index + 1) * chunk_size
        #             _chunk = pb_data[start:end]
        #             # チャンク処理を模擬（no-op）
        #         send_end_time = time.perf_counter()

        #         # サーバ側受信・復元（模擬）計測
        #         server_receive_start_time = time.perf_counter()

        #         # dict 起源のメッセージであれば CompressedSparseConvTensor をパースして復元
        #         if isinstance(send_data, dict):
        #             from .compressed_sparseconv_pb2 import CompressedSparseConvTensor

        #             received_comp = CompressedSparseConvTensor()
        #             received_comp.ParseFromString(pb_data)

        #             # features 復元
        #             feat_cols = None
        #             features_np = None
        #             # int8 ケース
        #             if received_comp.features_int8:
        #                 q = np.frombuffer(received_comp.features_int8, dtype=np.int8)
        #                 features_shape = tuple(received_comp.features_shape) if len(received_comp.features_shape) > 0 else None
        #                 if features_shape is not None:
        #                     q = q.reshape(features_shape)
        #                 scale = float(received_comp.scale) if received_comp.scale != 0.0 else 1.0
        #                 features_np = (q.astype(np.float32)) * scale
        #                 feat_cols = features_shape[1] if features_shape is not None and len(features_shape) > 1 else -1
        #             # float16 ケース
        #             elif received_comp.features_f16:
        #                 f16 = np.frombuffer(received_comp.features_f16, dtype=np.float16)
        #                 features_shape = tuple(received_comp.features_shape) if len(received_comp.features_shape) > 0 else None
        #                 if features_shape is not None:
        #                     f16 = f16.reshape(features_shape)
        #                 features_np = f16.astype(np.float32)
        #                 feat_cols = features_shape[1] if features_shape is not None and len(features_shape) > 1 else -1
        #             # float32 ケース
        #             elif received_comp.features_f32:
        #                 f32 = np.frombuffer(received_comp.features_f32, dtype=np.float32)
        #                 features_shape = tuple(received_comp.features_shape) if len(received_comp.features_shape) > 0 else None
        #                 if features_shape is not None:
        #                     f32 = f32.reshape(features_shape)
        #                 features_np = f32
        #                 feat_cols = features_shape[1] if features_shape is not None and len(features_shape) > 1 else -1
        #             else:
        #                 features_np = np.zeros((0,), dtype=np.float32)
        #                 feat_cols = -1

        #             # indices 復元
        #             if received_comp.indices:
        #                 indices_np = np.frombuffer(received_comp.indices, dtype=np.int32)
        #                 # インデックス列数は通常 4
        #                 idx_cols = 4
        #                 if indices_np.size > 0:
        #                     indices_np = indices_np.reshape(-1, idx_cols)
        #             else:
        #                 indices_np = np.zeros((0,4), dtype=np.int32)

        #             spatial_shape = np.array(received_comp.spatial_shape, dtype=np.int32) if len(received_comp.spatial_shape) > 0 else np.array([], dtype=np.int32)
        #             batch_size = int(received_comp.batch_size) if received_comp.batch_size != 0 else 1

        #             # デバイスは利用可能なら GPU を使う（従来コード互換のため）
        #             device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        #             features_t = torch.tensor(features_np, device=device)
        #             indices_t = torch.tensor(indices_np, device=device)
        #             reconstructed = spconv.SparseConvTensor(features_t, indices_t, spatial_shape, batch_size)

        #         else:
        #             # 既存の SparseConvTensorProto 経路
        #             received_proto = SparseConvTensorProto()
        #             received_proto.ParseFromString(pb_data)  # zlibなしで直接パース

        #             feat_cols = int(send_data.features.shape[1]) if hasattr(send_data, 'features') else -1
        #             idx_cols = int(send_data.indices.shape[1]) if hasattr(send_data, 'indices') else 4

        #             features_np = np.frombuffer(received_proto.features, dtype=np.float32)
        #             if feat_cols > 0:
        #                 features_np = features_np.reshape(-1, feat_cols)
        #             indices_np = np.frombuffer(received_proto.indices, dtype=np.int32).reshape(-1, idx_cols)
        #             spatial_shape = np.array(received_proto.shape, dtype=np.int32)
        #             batch_size = int(received_proto.batch_size)

        #             feat_device = send_data.features.device if hasattr(send_data.features, 'device') else torch.device('cpu')
        #             idx_device = send_data.indices.device if hasattr(send_data.indices, 'device') else torch.device('cpu')

        #             features_t = torch.tensor(features_np, device=feat_device)
        #             indices_t = torch.tensor(indices_np, device=idx_device)
        #             reconstructed = spconv.SparseConvTensor(features_t, indices_t, spatial_shape, batch_size)

        #         server_deserialize_end_time = time.perf_counter()

        #         # 結果保存
        #         reconstructed_map[key] = reconstructed
        #         per_edge_info[key] = {
        #             'data_size': data_size,
        #             'chunks': total_chunks,
        #             'serialize_time_ms': (send_prepare_end_time - send_prepare_start_time) * 1000.0,
        #             'send_time_ms': (send_end_time - send_prepare_end_time) * 1000.0,
        #             'server_receive_delay_ms': (server_receive_start_time - send_end_time) * 1000.0,
        #             'deserialize_time_ms': (server_deserialize_end_time - server_receive_start_time) * 1000.0,
        #             'features_bytes': features_bytes,
        #             'indices_bytes': indices_bytes,
        #             'other_bytes': other_bytes
        #         }

        #     # batch_dict を復元テンソルで上書き
        #     #            for k, v in reconstructed_map.items():
        #     #                batch_dict[k] = v
        #     # ここで一旦バッチを空にし、実際に送信されたデータのみで再構築します
        #     # これにより、送信側で削られた以外の情報が存在しない状況を再現して動作確認できます
        #     new_batch = {}
        #     for k, v in reconstructed_map.items():
        #         new_batch[k] = v
        #     # batch_size は圧縮辞書側で指定されている想定ですが、簡易検証のため 1 を設定
        #     new_batch['batch_size'] = 1
        #     batch_dict = new_batch

        #     # 残りのモジュールを（サーバ側として）実行
        #     for cur_module in self.module_list[5:]:
        #         batch_dict = cur_module(batch_dict)

        #     # 日本語で各エッジ情報を出力
        #     for idx, key in enumerate(present_keys):
        #         info = per_edge_info[key]
        #         print(f"[模擬転送][エッジ {idx}] キー: {key}")
        #         print("  データサイズ（バイト）:", info['data_size'])
        #         print("  チャンク数:", info['chunks'])
        #         print(f"  シリアライズ時間: {info['serialize_time_ms']:.3f} ms")
        #         print(f"  送信時間（模擬）: {info['send_time_ms']:.3f} ms")
        #         print(f"  サーバ受信開始までの遅延: {info['server_receive_delay_ms']:.3f} ms")
        #         print(f"  デシリアライズ時間: {info['deserialize_time_ms']:.3f} ms")
        #         print(f"  features バイト数: {info['features_bytes']}")
        #         print(f"  indices バイト数: {info['indices_bytes']}")
        #         print(f"  その他 バイト数: {info['other_bytes']}")

        #     # in-process 実行時は per_edge_info を保存して外部から参照できるようにする
        #     try:
        #         self._last_data_size_info = per_edge_info
        #     except Exception:
        #         pass

        # 通常の終了処理
        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()

            ret_dict = {
                'loss': loss
            }
            return ret_dict, tb_dict, disp_dict
        else:
            pred_dicts, recall_dicts = self.post_processing(batch_dict)
            return pred_dicts, recall_dicts
            # return ([], {})

    def get_training_loss(self):
        disp_dict = {}
        loss = 0
        
        loss_rpn, tb_dict = self.dense_head.get_loss()
        loss_rcnn, tb_dict = self.roi_head.get_loss(tb_dict)

        loss = loss + loss_rpn + loss_rcnn
        
        if hasattr(self.backbone_3d, 'get_loss'):
            loss_backbone3d, tb_dict = self.backbone_3d.get_loss(tb_dict)
            loss += loss_backbone3d
            
        return loss, tb_dict, disp_dict


class VoxelRCNN_Multi_Encoder_Quantization_Edge(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()

    def forward(self, batch_dict, client_socket):
        # エッジ側処理を実行
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        send_prepare_start_time = time.perf_counter()

        # 送信対象を取得（最初に見つかったキー）
        send_data = next((batch_dict[key] for key in key_candidates if key in batch_dict), None)
        if send_data is None:
            return None, None, None, None

        # dict（圧縮データ）の場合は CompressedSparseConvTensor を使ってシリアライズ
        if isinstance(send_data, dict):
            from .compressed_sparseconv_pb2 import CompressedSparseConvTensor

            comp_msg = CompressedSparseConvTensor(
                precision=str(send_data.get('precision', '')),
                features_int8=send_data.get('features_int8', b''),
                features_f16=send_data.get('features_f16', b''),
                features_f32=send_data.get('features_f32', b''),
                features_shape=list(send_data.get('features_shape', [])),
                scale=float(send_data.get('scale', 1.0)) if ('scale' in send_data) else 0.0,
                indices=send_data.get('indices', b''),
                spatial_shape=list(send_data.get('spatial_shape', [])),
                batch_size=int(send_data.get('batch_size', 1))
            )
            pb_data = comp_msg.SerializeToString()
        else:
            # 既存ケース: spconv.SparseConvTensor オブジェクトを期待
            pb_data = SparseConvTensorProto(
                features=send_data.features.cpu().numpy().astype(np.float32).tobytes(),
                indices=send_data.indices.cpu().numpy().astype(np.int32).tobytes(),
                shape=np.array(send_data.spatial_shape).astype(np.int32).tolist(),
                batch_size=int(send_data.batch_size)
            ).SerializeToString()

        send_prepare_end_time = time.perf_counter()

        # データサイズ・チャンク数（エッジ側での計測をフラグで制御）
        if EDGE_MEASURE_DATA_SIZE:
            data_size = len(pb_data)
            total_chunks = (data_size + chunk_size - 1) // chunk_size
        else:
            data_size = 0
            total_chunks = 0

        # 送信データ内訳（features / indices / その他）を計算（フラグ無効なら 0 で埋める）
        features_bytes = 0
        indices_bytes = 0
        other_bytes = 0
        if EDGE_MEASURE_DATA_SIZE:
            try:
                if isinstance(send_data, dict):
                    # dict から直接バイト列長を取得
                    if send_data.get('features_int8') is not None:
                        features_bytes = len(send_data.get('features_int8'))
                    elif send_data.get('features_f16') is not None:
                        features_bytes = len(send_data.get('features_f16'))
                    elif send_data.get('features_f32') is not None:
                        features_bytes = len(send_data.get('features_f32'))
                    indices_bytes = len(send_data.get('indices', b'')) if send_data.get('indices') is not None else 0
                    # proto 上のその他部分は差し引きで求める
                    other_bytes = max(0, data_size - (features_bytes + indices_bytes))
                else:
                    # 非 dict ケース: 元データから推定
                    try:
                        feat_bytes = send_data.features.cpu().numpy().astype(np.float32).tobytes()
                        features_bytes = len(feat_bytes)
                    except Exception:
                        features_bytes = 0
                    try:
                        idx_bytes = send_data.indices.cpu().numpy().astype(np.int32).tobytes()
                        indices_bytes = len(idx_bytes)
                    except Exception:
                        indices_bytes = 0
                    other_bytes = max(0, data_size - (features_bytes + indices_bytes))
            except Exception:
                features_bytes = 0
                indices_bytes = 0
                other_bytes = data_size
        else:
            features_bytes = 0
            indices_bytes = 0
            other_bytes = 0

        # --- 追加: エッジ側詳細デバッグ出力（送信前、ソケット情報を含む） ---
        try:
            try:
                conn_info = f"fileno={client_socket.fileno()}"
                try:
                    peer = client_socket.getpeername()
                    conn_info += f" peer={peer}"
                except Exception:
                    pass
            except Exception:
                conn_info = "client_socket=unknown"

            # features サンプル取得
            feat_sample = []
            feat_shape = None
            feat_dtype = None
            if isinstance(send_data, dict):
                try:
                    if send_data.get('features_f32'):
                        arr = np.frombuffer(send_data.get('features_f32'), dtype=np.float32)
                        features_shape = tuple(send_data.get('features_shape')) if send_data.get('features_shape') else None
                        if features_shape is not None:
                            arr = arr.reshape(features_shape)
                        feat_shape = arr.shape
                        feat_dtype = 'float32'
                        feat_sample = arr.ravel()[:min(12, arr.size)].tolist()
                    elif send_data.get('features_f16'):
                        arr = np.frombuffer(send_data.get('features_f16'), dtype=np.float16).astype(np.float32)
                        features_shape = tuple(send_data.get('features_shape')) if send_data.get('features_shape') else None
                        if features_shape is not None:
                            arr = arr.reshape(features_shape)
                        feat_shape = arr.shape
                        feat_dtype = 'float16'
                        feat_sample = arr.ravel()[:min(12, arr.size)].tolist()
                    elif send_data.get('features_int8'):
                        q = np.frombuffer(send_data.get('features_int8'), dtype=np.int8).astype(np.float32)
                        features_shape = tuple(send_data.get('features_shape')) if send_data.get('features_shape') else None
                        if features_shape is not None:
                            q = q.reshape(features_shape)
                        feat_shape = q.shape
                        feat_dtype = 'int8'
                        feat_sample = q.ravel()[:min(12, q.size)].tolist()
                except Exception:
                    pass
            else:
                try:
                    f_np = send_data.features.cpu().numpy()
                    feat_shape = f_np.shape
                    try:
                        feat_dtype = str(send_data.features.dtype)
                    except Exception:
                        feat_dtype = str(f_np.dtype)
                    feat_sample = f_np.ravel()[:min(12, f_np.size)].tolist()
                except Exception:
                    pass

            # indices サンプル取得
            idx_sample = []
            idx_shape = None
            if isinstance(send_data, dict):
                try:
                    idx_bytes = send_data.get('indices', b'')
                    if idx_bytes:
                        idx_arr = np.frombuffer(idx_bytes, dtype=np.int32)
                        if idx_arr.size > 0:
                            try:
                                idx_arr = idx_arr.reshape(-1, 4)
                                idx_shape = idx_arr.shape
                                idx_sample = idx_arr[:min(6, idx_arr.shape[0]), :].tolist()
                            except Exception:
                                idx_shape = (idx_arr.size,)
                                idx_sample = idx_arr.ravel()[:min(12, idx_arr.size)].tolist()
                except Exception:
                    pass
            else:
                try:
                    idx_np = send_data.indices.cpu().numpy()
                    idx_shape = idx_np.shape
                    idx_sample = idx_np[:min(6, idx_np.shape[0]), :].tolist()
                except Exception:
                    pass

            try:
                sp = send_data.get('spatial_shape') if isinstance(send_data, dict) else getattr(send_data, 'spatial_shape', None)
            except Exception:
                sp = None
            try:
                bs = send_data.get('batch_size') if isinstance(send_data, dict) else getattr(send_data, 'batch_size', None)
            except Exception:
                bs = None

            # print(f"[DEBUG-SEND] {conn_info} total_len={data_size} chunks={(data_size + chunk_size - 1) // chunk_size if data_size>0 else 0} features_bytes={features_bytes} indices_bytes={indices_bytes} other_bytes={other_bytes}")
            # print(f"[DEBUG-SEND] features.shape={feat_shape} dtype={feat_dtype} sample={feat_sample}")
            # print(f"[DEBUG-SEND] indices.shape={idx_shape} sample={idx_sample}")
            # print(f"[DEBUG-SEND] spatial_shape={sp} batch_size={bs}")
        except Exception:
            pass
        # --- 追加ここまで ---

        # 長さプレフィックス送信（8バイト big-endian） + チャンク送信
        total_len = len(pb_data)
        # 送信開始時刻はシリアライズ終了と同一に扱う
        client_socket.sendall(struct.pack('!Q', total_len))
        total_chunks = (total_len + chunk_size - 1) // chunk_size
        for chunk_index in range(total_chunks):
            start = chunk_index * chunk_size
            end = (chunk_index + 1) * chunk_size
            chunk_data = pb_data[start:end]
            client_socket.sendall(chunk_data)

        send_end_time = time.perf_counter()

        # サーバからの完了通知を待つ
        edge_end_time = None
        end_notify = client_socket.recv(1)
        if end_notify == b"E":
            edge_end_time = time.perf_counter()

        # 戻り値: シリアライズ前開始, シリアライズ終了, 送信終了, エッジ終了(ACK受信)
        return send_prepare_start_time, send_prepare_end_time, send_end_time, edge_end_time

    def get_training_loss(self):
        disp_dict = {}
        loss = 0
        
        loss_rpn, tb_dict = self.dense_head.get_loss()
        loss_rcnn, tb_dict = self.roi_head.get_loss(tb_dict)

        loss = loss + loss_rpn + loss_rcnn
        
        if hasattr(self.backbone_3d, 'get_loss'):
            loss_backbone3d, tb_dict = self.backbone_3d.get_loss(tb_dict)
            loss += loss_backbone3d
            
        return loss, tb_dict, disp_dict


class VoxelRCNN_Multi_Encoder_Quantization_Server(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()
        # Executor for parallel receive+parse per connection (low-overhead threads)
        self._recv_executor = ThreadPoolExecutor(max_workers=2)

    def _recv_exact(self, conn, n):
        buf = b''
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                raise ConnectionError('connection closed')
            buf += chunk
        return buf

    def _recv_full_message(self, conn):
        # 長さプレフィックス(8バイト big-endian) を受信して、その長さ分を正確に受信する
        try:
            len_bytes = self._recv_exact(conn, 8)
        except ConnectionError:
            return b''
        total_len = struct.unpack('!Q', len_bytes)[0]
        if total_len == 0:
            return b''
        try:
            return self._recv_exact(conn, total_len)
        except ConnectionError:
            return b''

    def _recv_and_parse(self, conn):
        """Blocking: receive full protobuf bytes from conn then parse and reconstruct SparseConvTensor.
        Returns (reconstructed, meta_dict).
        """
        # receive
        pb_bytes = self._recv_full_message(conn)

        meta = {}
        meta['data_size'] = len(pb_bytes)
        meta['chunks'] = (meta['data_size'] + chunk_size - 1) // chunk_size if meta['data_size'] > 0 else 0

        # parse and measure
        parse_start = time.perf_counter()
        # Try compressed format first
        try:
            from .compressed_sparseconv_pb2 import CompressedSparseConvTensor
            comp = CompressedSparseConvTensor()
            comp.ParseFromString(pb_bytes)
            is_comp = bool(comp.features_int8 or comp.features_f16 or comp.features_f32 or comp.indices)
        except Exception:
            comp = None
            is_comp = False

        if is_comp and comp is not None:
            # CompressedSparseConvTensor path
            received_comp = comp

            # features 復元
            feat_cols = None
            features_np = None
            if received_comp.features_int8:
                q = np.frombuffer(received_comp.features_int8, dtype=np.int8)
                features_shape = tuple(received_comp.features_shape) if len(received_comp.features_shape) > 0 else None
                if features_shape is not None:
                    q = q.reshape(features_shape)
                scale = float(received_comp.scale) if received_comp.scale != 0.0 else 1.0
                features_np = (q.astype(np.float32)) * scale
                feat_cols = features_shape[1] if features_shape is not None and len(features_shape) > 1 else -1
            elif received_comp.features_f16:
                f16 = np.frombuffer(received_comp.features_f16, dtype=np.float16)
                features_shape = tuple(received_comp.features_shape) if len(received_comp.features_shape) > 0 else None
                if features_shape is not None:
                    f16 = f16.reshape(features_shape)
                features_np = f16.astype(np.float32)
                feat_cols = features_shape[1] if features_shape is not None and len(features_shape) > 1 else -1
            elif received_comp.features_f32:
                f32 = np.frombuffer(received_comp.features_f32, dtype=np.float32)
                features_shape = tuple(received_comp.features_shape) if len(received_comp.features_shape) > 0 else None
                if features_shape is not None:
                    f32 = f32.reshape(features_shape)
                features_np = f32
                feat_cols = features_shape[1] if features_shape is not None and len(features_shape) > 1 else -1
            else:
                features_np = np.zeros((0,), dtype=np.float32)
                feat_cols = -1

            # indices 復元
            if received_comp.indices:
                indices_np = np.frombuffer(received_comp.indices, dtype=np.int32)
                idx_cols = 4
                if indices_np.size > 0:
                    indices_np = indices_np.reshape(-1, idx_cols)
            else:
                indices_np = np.zeros((0,4), dtype=np.int32)

            spatial_shape = np.array(received_comp.spatial_shape, dtype=np.int32) if len(received_comp.spatial_shape) > 0 else np.array([], dtype=np.int32)
            batch_size = int(received_comp.batch_size) if received_comp.batch_size != 0 else 1

            features_bytes = len(received_comp.features_int8) if received_comp.features_int8 else (len(received_comp.features_f16) if received_comp.features_f16 else (len(received_comp.features_f32) if received_comp.features_f32 else 0))
            indices_bytes = len(received_comp.indices) if received_comp.indices else 0
            other_bytes = max(0, meta['data_size'] - (features_bytes + indices_bytes))

        else:
            # SparseConvTensorProto path
            received_proto = SparseConvTensorProto()
            received_proto.ParseFromString(pb_bytes)

            features_np = np.frombuffer(received_proto.features, dtype=np.float32)
            indices_np = np.frombuffer(received_proto.indices, dtype=np.int32)
            idx_cols = 4
            if indices_np.size > 0:
                indices_np = indices_np.reshape(-1, idx_cols)
            else:
                indices_np = np.zeros((0, idx_cols), dtype=np.int32)

            num_points = indices_np.shape[0]
            if num_points > 0 and features_np.size % num_points == 0:
                feat_cols = features_np.size // num_points
                features_np = features_np.reshape(-1, feat_cols)
            else:
                features_np = features_np.reshape(-1, 1) if features_np.size > 0 else np.zeros((0,1), dtype=np.float32)

            spatial_shape = np.array(received_proto.shape, dtype=np.int32)
            batch_size = int(received_proto.batch_size)

            features_bytes = len(received_proto.features) if received_proto.features else 0
            indices_bytes = len(received_proto.indices) if received_proto.indices else 0
            other_bytes = max(0, meta['data_size'] - (features_bytes + indices_bytes))

        # construct tensors and SparseConvTensor

        # --- 追加: spatial_shape が空または次元不一致の場合は indices から推定してフォールバック ---
        try:
            needs_infer = (spatial_shape is None) or (hasattr(spatial_shape, 'size') and spatial_shape.size == 0) or (len(spatial_shape) != 3)
        except Exception:
            needs_infer = True

        if needs_infer:
            try:
                if isinstance(indices_np, np.ndarray) and indices_np.size > 0 and indices_np.ndim == 2 and indices_np.shape[1] >= 4:
                    # indices のフォーマットは通常 [batch_idx, z, y, x]
                    coords = indices_np[:, 1:4]
                    max_coords = coords.max(axis=0)
                    spatial_shape = (max_coords + 1).astype(np.int32)
                else:
                    # フォールバック：小さなデフォルト形状を使用
                    spatial_shape = np.array([1, 1, 1], dtype=np.int32)
            except Exception:
                spatial_shape = np.array([1, 1, 1], dtype=np.int32)
        # --- 追加終了 ---

        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        features_t = torch.tensor(features_np, device=device)
        indices_t = torch.tensor(indices_np, device=device)

        # --- 変更: 自動補正を行わず、受信データの診断情報を収集して meta に格納 ---
        # 1 次元配列なら列ベクトル化
        if features_t.dim() == 1:
            features_t = features_t.unsqueeze(1)

        # 受信側の特徴・インデックス形状を取得
        try:
            recv_feat_shape = tuple(features_t.size())
        except Exception:
            recv_feat_shape = (0, 0)
        try:
            indices_shape = tuple(indices_t.size())
        except Exception:
            indices_shape = (0, 0)

        recv_feature_channels = int(recv_feat_shape[1]) if len(recv_feat_shape) > 1 else 0

        # モデル側が期待する入力チャネル数を推測（可能であれば）
        expected_channels = None
        try:
            if hasattr(self, 'module_list') and len(self.module_list) > 5:
                mod = self.module_list[5]
                if hasattr(mod, 'in_channels'):
                    expected_channels = int(getattr(mod, 'in_channels'))
                elif hasattr(mod, 'in_chans'):
                    expected_channels = int(getattr(mod, 'in_chans'))
        except Exception:
            expected_channels = None

        # spatial_shape をリストに変換してメタに含める
        try:
            inferred_spatial = spatial_shape.tolist() if hasattr(spatial_shape, 'tolist') else list(spatial_shape)
        except Exception:
            inferred_spatial = []

        meta['recv_features_shape'] = list(recv_feat_shape)
        meta['recv_feature_channels'] = int(recv_feature_channels)
        meta['indices_shape'] = list(indices_shape)
        meta['inferred_spatial_shape'] = inferred_spatial
        meta['model_expected_in_channels'] = int(expected_channels) if expected_channels is not None else None

        # 詳細デバッグ出力: 接続, サイズ, 形状, 型, サンプルを表示（分割構成での差異確認用）
        try:
            conn_info = f"fileno={conn.fileno()}"
            try:
                peer = conn.getpeername()
                conn_info += f" peer={peer}"
            except Exception:
                pass
        except Exception:
            conn_info = "conn=unknown"

        # features のサンプル (最大 12 要素)
        try:
            feat_np = features_t.detach().cpu().numpy()
            feat_sample = feat_np.ravel()[:min(12, feat_np.size)].tolist() if feat_np.size > 0 else []
        except Exception:
            feat_sample = []

        # indices のサンプル (最大 6 行)
        try:
            idx_np = indices_t.detach().cpu().numpy()
            if idx_np.size > 0 and idx_np.ndim == 2:
                idx_sample = idx_np[:min(6, idx_np.shape[0]), :].tolist()
            else:
                idx_sample = idx_np.ravel()[:min(12, idx_np.size)].tolist() if idx_np.size > 0 else []
        except Exception:
            idx_sample = []

        # print(f"[DEBUG-RECV] {conn_info} data_size={meta['data_size']} chunks={meta['chunks']} features_bytes={features_bytes} indices_bytes={indices_bytes} other_bytes={other_bytes}")
        # print(f"[DEBUG-RECV] features.shape={meta['recv_features_shape']} dtype={getattr(features_t, 'dtype', None)} sample={feat_sample}")
        # print(f"[DEBUG-RECV] indices.shape={meta['indices_shape']} dtype={getattr(indices_t, 'dtype', None)} sample={idx_sample}")
        # print(f"[DEBUG-RECV] spatial_shape={meta['inferred_spatial_shape']} batch_size={batch_size} expected_in_channels={meta['model_expected_in_channels']}")

        # # 可能なら、最初に features を受け取るモジュールの簡易情報を出す
        # try:
        #     if hasattr(self, 'module_list') and len(self.module_list) > 5:
        #         mod = self.module_list[5]
        #         attrs = {}
        #         for a in ('in_channels', 'in_chans', 'out_channels'):
        #             if hasattr(mod, a):
        #                 try:
        #                     attrs[a] = getattr(mod, a)
        #                 except Exception:
        #                     attrs[a] = None
        #         print(f"[DEBUG-RECV] consuming_module={type(mod).__name__} attrs={attrs}")
        # except Exception:
        #     pass

        reconstructed = spconv.SparseConvTensor(features_t, indices_t, spatial_shape, batch_size)

        parse_end = time.perf_counter()
        meta['deserialize_time_ms'] = (parse_end - parse_start) * 1000.0
        meta['features_bytes'] = int(features_bytes)
        meta['indices_bytes'] = int(indices_bytes)
        meta['other_bytes'] = int(other_bytes)

        return reconstructed, meta

    # 変更: 前提として conn1, conn2 は forward を呼ぶ前に接続済みであること
    def forward(self, conn1, conn2):
        """
        サーバ側 forward: 事前に accept して渡されたコネクション conn1, conn2 を使って
        受信→処理→応答 を行う。ソケットの生成/accept/クローズは呼び出し側で行うこと。
        """

        decompression_end_time = 0.0
        integraion_end_time = 0.0

        server_start_time = time.perf_counter()

        # 並列に受信＋パースを実行（ThreadPoolExecutor）
        fut1 = self._recv_executor.submit(self._recv_and_parse, conn1)
        fut2 = self._recv_executor.submit(self._recv_and_parse, conn2)

        # 両方の再構築が終わるまで待つ
        recon1, meta1 = fut1.result()
        recon2, meta2 = fut2.result()

        end_all_deserialize_time = time.perf_counter()

        # 受信データをバッチに格納
        batch_dict = {
            "x_conv1_points_1": recon1,
            "x_conv1_points_2": recon2,
            "batch_size": 1
        }
        # optional: collect per-edge meta info (keys follow previous simulated layout where possible)
        per_edge_info = {
            'x_conv1_points_1': meta1,
            'x_conv1_points_2': meta2
        }

        # モデルの残り処理を実行
        for i, cur_module in enumerate(self.module_list):
            batch_dict = cur_module(batch_dict)
            if i == 0:
                decompression_end_time = time.perf_counter()
            if i == 1:
                integraion_end_time = time.perf_counter()

        # 処理完了をエッジへ通知（ACK）
        try:
            conn1.sendall(b"E")
        except Exception:
            pass
        try:
            conn2.sendall(b"E")
        except Exception:
            pass

        # 注意: ソケットのクローズは呼び出し元の責任とする

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()
            ret_dict = {'loss': loss}
            return ret_dict, tb_dict, disp_dict
        else:
            pred_dicts, recall_dicts = self.post_processing(batch_dict)
            # 出力に per_edge_info とタイムスタンプを含める
            return pred_dicts, recall_dicts, per_edge_info, [server_start_time, end_all_deserialize_time, decompression_end_time, integraion_end_time]

    def get_training_loss(self):
        disp_dict = {}
        loss = 0
        
        loss_rpn, tb_dict = self.dense_head.get_loss()
        loss_rcnn, tb_dict = self.roi_head.get_loss(tb_dict)

        loss = loss + loss_rpn + loss_rcnn
        
        if hasattr(self.backbone_3d, 'get_loss'):
            loss_backbone3d, tb_dict = self.backbone_3d.get_loss(tb_dict)
            loss += loss_backbone3d
            
        return loss, tb_dict, disp_dict
