import time
import pickle
import numpy as np
import msgpack
import zlib
import torch

from ...utils.spconv_utils import replace_feature, spconv

from .sparseconv_pb2 import SparseConvTensorProto

from .detector3d_template import Detector3DTemplate

key_candidates = ["x_conv1_points_1", "x_conv1_points_2"]
elements = ["x_conv1", "batch_size"]

chunk_size = 1024 * 1024

class VoxelRCNN_Multi(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()
        # in-process 実行時に最後に計測された per-edge データサイズ情報を保持
        self._last_data_size_info = None

    def forward(self, batch_dict):
        # for i, cur_module in enumerate(self.module_list):
        #     batch_dict = cur_module(batch_dict)

        # 最初の4つのモジュールを実行（エッジ処理の分割点までを模擬）
        for i, cur_module in enumerate(self.module_list):
            if i < 4:
                batch_dict = cur_module(batch_dict)
            else:
                break

        # 送信可能なキーをすべて集める（複数エッジ対応）
        present_keys = [k for k in key_candidates if k in batch_dict]
        if not present_keys:
            # 送信するデータがなければ通常のパイプラインを継続
            for cur_module in self.module_list[4:]:
                batch_dict = cur_module(batch_dict)
        else:
            # 各エッジ（キー）ごとにシリアライズ→模擬送信→受信復元を行う
            per_edge_info = {}
            reconstructed_map = {}

            for key in present_keys:
                send_data = batch_dict[key]

                print(f'x_conv1.features:\n{send_data.features}')
                print(f'x_conv1.features.shape: {send_data.features.shape}')

                # シリアライズ計測
                send_prepare_start_time = time.perf_counter()
                pb_data = SparseConvTensorProto(
                    features=send_data.features.cpu().numpy().astype(np.float32).tobytes(),
                    indices=send_data.indices.cpu().numpy().astype(np.int32).tobytes(),
                    shape=np.array(send_data.spatial_shape).astype(np.int32).tolist(),
                    batch_size=int(send_data.batch_size)
                ).SerializeToString()
                send_prepare_end_time = time.perf_counter()

                # データサイズ・チャンク数
                data_size = len(pb_data)
                total_chunks = (data_size + chunk_size - 1) // chunk_size

                # 送信データ内訳（features / indices / その他）を計算
                features_bytes = 0
                indices_bytes = 0
                other_bytes = 0
                try:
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

                # 送信（模擬）計測
                send_start_time = time.perf_counter()
                for chunk_index in range(total_chunks):
                    start = chunk_index * chunk_size
                    end = (chunk_index + 1) * chunk_size
                    _chunk = pb_data[start:end]
                send_end_time = time.perf_counter()

                # サーバ側受信・復元（模擬）計測
                server_receive_start_time = time.perf_counter()
                received_proto = SparseConvTensorProto()
                received_proto.ParseFromString(pb_data)  # zlibなしで直接パース

                # 復元
                feat_cols = int(send_data.features.shape[1]) if hasattr(send_data, 'features') else -1
                idx_cols = int(send_data.indices.shape[1]) if hasattr(send_data, 'indices') else 4

                features_np = np.frombuffer(received_proto.features, dtype=np.float32)
                if feat_cols > 0:
                    features_np = features_np.reshape(-1, feat_cols)
                indices_np = np.frombuffer(received_proto.indices, dtype=np.int32).reshape(-1, idx_cols)
                spatial_shape = np.array(received_proto.shape, dtype=np.int32)
                batch_size = int(received_proto.batch_size)

                feat_device = send_data.features.device if hasattr(send_data.features, 'device') else torch.device('cpu')
                idx_device = send_data.indices.device if hasattr(send_data.indices, 'device') else torch.device('cpu')

                features_t = torch.tensor(features_np, device=feat_device)
                indices_t = torch.tensor(indices_np, device=idx_device)
                reconstructed = spconv.SparseConvTensor(features_t, indices_t, spatial_shape, batch_size)

                server_deserialize_end_time = time.perf_counter()

                # 結果保存
                reconstructed_map[key] = reconstructed
                per_edge_info[key] = {
                    'data_size': data_size,
                    'chunks': total_chunks,
                    'features_bytes': features_bytes,
                    'indices_bytes': indices_bytes,
                    'other_bytes': other_bytes,
                    'serialize_time_ms': (send_prepare_end_time - send_prepare_start_time) * 1000.0,
                    'send_time_ms': (send_end_time - send_start_time) * 1000.0,
                    'server_receive_delay_ms': (server_receive_start_time - send_end_time) * 1000.0,
                    'deserialize_time_ms': (server_deserialize_end_time - server_receive_start_time) * 1000.0
                }

            # batch_dict を復元テンソルで上書き（送信されたデータのみで構成）
            new_batch = {}
            for k, v in reconstructed_map.items():
                new_batch[k] = v
            new_batch['batch_size'] = 1
            batch_dict = new_batch

            # 残りのモジュールを（サーバ側として）実行
            for cur_module in self.module_list[4:]:
                batch_dict = cur_module(batch_dict)

            # 日本語で各エッジ情報を出力
            for idx, key in enumerate(present_keys):
                info = per_edge_info[key]
                print(f"[模擬転送][エッジ {idx}] キー: {key}")
                print("  データサイズ（バイト）:", info['data_size'])
                print("  チャンク数:", info['chunks'])
                print("  features バイト数:", info.get('features_bytes', 0))
                print("  indices バイト数:", info.get('indices_bytes', 0))
                print("  その他バイト数:", info.get('other_bytes', 0))
                print(f"  シリアライズ時間: {info['serialize_time_ms']:.3f} ms")
                print(f"  送信時間（模擬）: {info['send_time_ms']:.3f} ms")
                print(f"  サーバ受信開始までの遅延: {info['server_receive_delay_ms']:.3f} ms")
                print(f"  デシリアライズ時間: {info['deserialize_time_ms']:.3f} ms")

            # in-process 実行時は per_edge_info を保存して外部から参照できるようにする
            try:
                self._last_data_size_info = per_edge_info
            except Exception:
                pass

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
