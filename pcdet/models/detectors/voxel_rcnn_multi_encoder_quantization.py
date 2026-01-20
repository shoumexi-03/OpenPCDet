import time
import pickle
import numpy as np
import msgpack
import zlib
import torch
import os

from ...utils.spconv_utils import replace_feature, spconv

from .sparseconv_pb2 import SparseConvTensorProto

from .detector3d_template import Detector3DTemplate

key_candidates = ["x_conv1_points_1", "x_conv1_points_2"]
elements = ["x_conv1", "batch_size"]

chunk_size = 1024 * 1024

class VoxelRCNN_Multi_Encoder_Quantization(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()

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

        #         # データサイズ・チャンク数
        #         data_size = len(pb_data)
        #         total_chunks = (data_size + chunk_size - 1) // chunk_size

        #         # 送信データ内訳（features / indices / その他）を計算
        #         features_bytes = 0
        #         indices_bytes = 0
        #         other_bytes = 0
        #         try:
        #             if isinstance(send_data, dict):
        #                 # dict から直接バイト列長を取得
        #                 if send_data.get('features_int8') is not None:
        #                     features_bytes = len(send_data.get('features_int8'))
        #                 elif send_data.get('features_f16') is not None:
        #                     features_bytes = len(send_data.get('features_f16'))
        #                 elif send_data.get('features_f32') is not None:
        #                     features_bytes = len(send_data.get('features_f32'))
        #                 indices_bytes = len(send_data.get('indices', b'')) if send_data.get('indices') is not None else 0
        #                 # proto 上のその他部分は差し引きで求める
        #                 other_bytes = max(0, data_size - (features_bytes + indices_bytes))
        #             else:
        #                 # 非 dict ケース: 元データから推定
        #                 try:
        #                     feat_bytes = send_data.features.cpu().numpy().astype(np.float32).tobytes()
        #                     features_bytes = len(feat_bytes)
        #                 except Exception:
        #                     features_bytes = 0
        #                 try:
        #                     idx_bytes = send_data.indices.cpu().numpy().astype(np.int32).tobytes()
        #                     indices_bytes = len(idx_bytes)
        #                 except Exception:
        #                     indices_bytes = 0
        #                 other_bytes = max(0, data_size - (features_bytes + indices_bytes))
        #         except Exception:
        #             features_bytes = 0
        #             indices_bytes = 0
        #             other_bytes = data_size

        #         # 送信（模擬）計測
        #         send_start_time = time.perf_counter()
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
        #             'send_time_ms': (send_end_time - send_start_time) * 1000.0,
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


class VoxelRCNN_Multi_Edge(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()

    def forward(self, batch_dict, client_socket):
        # print("VoxelRCNN_Multi_Edge")
        # print(batch_dict)
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        # print("Finish head model")

        send_prepare_start_time = time.perf_counter() # 送信準備開始時刻

        # batch_dictの"x_conv1_*"をシリアライズ
        send_data = next((batch_dict[key] for key in key_candidates if key in batch_dict), None)

        # ProtoBuf
        pb_data = SparseConvTensorProto(
            features=send_data.features.cpu().numpy().astype(np.float32).tobytes(),
            indices=send_data.indices.cpu().numpy().astype(np.int32).tobytes(),
            shape=np.array(send_data.spatial_shape).astype(np.int32).tolist(),
            batch_size=send_data.batch_size
        ).SerializeToString()
        zlib_pb_data = zlib.compress(pb_data) # zlib圧縮

        send_prepare_end_time = time.perf_counter() # 送信準備終了時刻
        # print("Finish serialize")

        # print(client_socket.getpeername())
        # print(f"pb_data size: {len(pb_data)}") # zlib圧縮でない場合
        print(f"zlib size: {len(zlib_pb_data)}") # zlib圧縮の場合

        # サーバにデータを送信
        total_chunks = (len(zlib_pb_data) + chunk_size - 1) // chunk_size
        # num_chunk = int(total_chunks / chunk_size) + 1
        # print(f"total_chunks: {total_chunks}")
        # for chunk_index in range(num_chunk):
        for chunk_index in range(total_chunks):
            start = chunk_index * chunk_size
            end = (chunk_index + 1) * chunk_size
            chunk_data = zlib_pb_data[start:end]
            # print(f"chunk_index: {chunk_index}, chunk_size: {len(chunk_data)}")
            client_socket.send(chunk_data)
        client_socket.send(b"END_OF_DATA")

        send_end_time = time.perf_counter() # エッジ処理終了時刻
        # print("Finish send")

        # サーバから処理が終了したことを受信し、時刻を取得
        end_notify = client_socket.recv(1)
        if end_notify == b"E":
            edge_end_time = time.perf_counter()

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

class VoxelRCNN_Multi_Server(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()

    def forward(self, events, received_data, data_lock):
        # print("VoxelRCNN_Multi_Server")

        # 各クライアントに開始を通知
        time.sleep(1)
        events['start'].set()
        server_start_time = time.perf_counter()
        
        events['processing'].wait()

        with data_lock:
            batch_dict = {
                "x_conv1_points_1": received_data[0],
                "x_conv1_points_2": received_data[1],
                "batch_size": 1
            }

        end_all_deserialize_time = time.perf_counter()
        # print("Finish deserialize")

        # print(batch_dict)
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        # for i, cur_module in enumerate(self.module_list):
        #     if i < 2:
        #         batch_dict = cur_module(batch_dict)
        #     else:
        #         break

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()

            ret_dict = {
                'loss': loss
            }
            return ret_dict, tb_dict, disp_dict
        else:
            pred_dicts, recall_dicts = self.post_processing(batch_dict)
            # return pred_dicts, recall_dicts
            return pred_dicts, recall_dicts, [server_start_time, end_all_deserialize_time]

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
