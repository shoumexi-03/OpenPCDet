import time
import pickle
import numpy as np
import msgpack
import zlib
import torch
import struct
from concurrent.futures import ThreadPoolExecutor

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
        for i, cur_module in enumerate(self.module_list):
            batch_dict = cur_module(batch_dict)

        # # 最初の4つのモジュールを実行（エッジ処理の分割点までを模擬）
        # for i, cur_module in enumerate(self.module_list):
        #     if i < 4:
        #         batch_dict = cur_module(batch_dict)
        #     else:
        #         break

        # # 送信可能なキーをすべて集める（複数エッジ対応）
        # present_keys = [k for k in key_candidates if k in batch_dict]
        # if not present_keys:
        #     # 送信するデータがなければ通常のパイプラインを継続
        #     for cur_module in self.module_list[4:]:
        #         batch_dict = cur_module(batch_dict)
        # else:
        #     # 各エッジ（キー）ごとにシリアライズ→模擬送信→受信復元を行う
        #     per_edge_info = {}
        #     reconstructed_map = {}

        #     for key in present_keys:
        #         send_data = batch_dict[key]

        #         print(f'x_conv1.features:\n{send_data.features}')
        #         print(f'x_conv1.features.shape: {send_data.features.shape}')

        #         # シリアライズ計測
        #         send_prepare_start_time = time.perf_counter()
        #         pb_data = SparseConvTensorProto(
        #             features=send_data.features.cpu().numpy().astype(np.float32).tobytes(),
        #             indices=send_data.indices.cpu().numpy().astype(np.int32).tobytes(),
        #             shape=np.array(send_data.spatial_shape).astype(np.int32).tolist(),
        #             batch_size=int(send_data.batch_size)
        #         ).SerializeToString()
        #         send_prepare_end_time = time.perf_counter()

        #         # データサイズ・チャンク数
        #         data_size = len(pb_data)
        #         total_chunks = (data_size + chunk_size - 1) // chunk_size

        #         # 送信データ内訳（features / indices / その他）を計算
        #         features_bytes = 0
        #         indices_bytes = 0
        #         other_bytes = 0
        #         try:
        #             try:
        #                 feat_bytes = send_data.features.cpu().numpy().astype(np.float32).tobytes()
        #                 features_bytes = len(feat_bytes)
        #             except Exception:
        #                 features_bytes = 0
        #             try:
        #                 idx_bytes = send_data.indices.cpu().numpy().astype(np.int32).tobytes()
        #                 indices_bytes = len(idx_bytes)
        #             except Exception:
        #                 indices_bytes = 0
        #             other_bytes = max(0, data_size - (features_bytes + indices_bytes))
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
        #         send_end_time = time.perf_counter()

        #         # サーバ側受信・復元（模擬）計測
        #         server_receive_start_time = time.perf_counter()
        #         received_proto = SparseConvTensorProto()
        #         received_proto.ParseFromString(pb_data)  # zlibなしで直接パース

        #         # 復元
        #         feat_cols = int(send_data.features.shape[1]) if hasattr(send_data, 'features') else -1
        #         idx_cols = int(send_data.indices.shape[1]) if hasattr(send_data, 'indices') else 4

        #         features_np = np.frombuffer(received_proto.features, dtype=np.float32)
        #         if feat_cols > 0:
        #             features_np = features_np.reshape(-1, feat_cols)
        #         indices_np = np.frombuffer(received_proto.indices, dtype=np.int32).reshape(-1, idx_cols)
        #         spatial_shape = np.array(received_proto.shape, dtype=np.int32)
        #         batch_size = int(received_proto.batch_size)

        #         feat_device = send_data.features.device if hasattr(send_data.features, 'device') else torch.device('cpu')
        #         idx_device = send_data.indices.device if hasattr(send_data.indices, 'device') else torch.device('cpu')

        #         features_t = torch.tensor(features_np, device=feat_device)
        #         indices_t = torch.tensor(indices_np, device=idx_device)
        #         reconstructed = spconv.SparseConvTensor(features_t, indices_t, spatial_shape, batch_size)

        #         server_deserialize_end_time = time.perf_counter()

        #         # 結果保存
        #         reconstructed_map[key] = reconstructed
        #         per_edge_info[key] = {
        #             'data_size': data_size,
        #             'chunks': total_chunks,
        #             'features_bytes': features_bytes,
        #             'indices_bytes': indices_bytes,
        #             'other_bytes': other_bytes,
        #             'serialize_time_ms': (send_prepare_end_time - send_prepare_start_time) * 1000.0,
        #             'send_time_ms': (send_end_time - send_start_time) * 1000.0,
        #             'server_receive_delay_ms': (server_receive_start_time - send_end_time) * 1000.0,
        #             'deserialize_time_ms': (server_deserialize_end_time - server_receive_start_time) * 1000.0
        #         }

        #     # batch_dict を復元テンソルで上書き（送信されたデータのみで構成）
        #     new_batch = {}
        #     for k, v in reconstructed_map.items():
        #         new_batch[k] = v
        #     new_batch['batch_size'] = 1
        #     batch_dict = new_batch

        #     # 残りのモジュールを（サーバ側として）実行
        #     for cur_module in self.module_list[4:]:
        #         batch_dict = cur_module(batch_dict)

        #     # 日本語で各エッジ情報を出力
        #     for idx, key in enumerate(present_keys):
        #         info = per_edge_info[key]
        #         print(f"[模擬転送][エッジ {idx}] キー: {key}")
        #         print("  データサイズ（バイト）:", info['data_size'])
        #         print("  チャンク数:", info['chunks'])
        #         print("  features バイト数:", info.get('features_bytes', 0))
        #         print("  indices バイト数:", info.get('indices_bytes', 0))
        #         print("  その他バイト数:", info.get('other_bytes', 0))
        #         print(f"  シリアライズ時間: {info['serialize_time_ms']:.3f} ms")
        #         print(f"  送信時間（模擬）: {info['send_time_ms']:.3f} ms")
        #         print(f"  サーバ受信開始までの遅延: {info['server_receive_delay_ms']:.3f} ms")
        #         print(f"  デシリアライズ時間: {info['deserialize_time_ms']:.3f} ms")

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
            self.compare_integration(batch_dict)
            pred_dicts, recall_dicts = self.post_processing(batch_dict)
            return pred_dicts, recall_dicts

    @torch.no_grad()
    def compare_integration(self, batch_dict):
        """
        中間特徴量レベルの座標変換の正当性検証:

        Path A (特徴量変換・現在の実装):
            points_2 → voxelize(sensor2空間) → VFE → head → transform_coordinates() → 統合空間のvoxel

        Path B (生点群変換):
            points_2の各点に変換行列を適用 → 統合空間でvoxelize → 統合空間のvoxel

        2つのvoxel集合のIoUが高ければ特徴量レベルの座標変換が正当化される。
        """
        from ..integration.transform_coordinates import transform_coordinates, transform_matrix

        device = batch_dict['voxel_features_points_2'].device
        voxel_size = self.integration.voxel_size
        point_cloud_range = self.integration.point_cloud_range
        batch_size = batch_dict['batch_size']
        voxel_scale = [1, 1, 1]

        # === Path A: 特徴量レベルの座標変換 (現在の実装) ===
        sp_input_2 = spconv.SparseConvTensor(
            features=batch_dict['voxel_features_points_2'],
            indices=batch_dict['voxel_coords_points_2'].int(),
            spatial_shape=self.backbone_3d_first_2.sparse_shape,
            batch_size=batch_size
        )
        sp_2_trans = transform_coordinates(sp_input_2, voxel_size, voxel_scale, point_cloud_range)
        voxels_feat = sp_2_trans.indices  # 統合空間のvoxel位置 [N, 4]: [batch, z, y, x]

        # === Path B: 生点群レベルの座標変換 ===
        # points_2: [N, 5] = [batch_idx, x, y, z, intensity]
        points_2 = batch_dict['points_2']
        xyz = points_2[:, 1:4]  # [N, 3]

        # 変換行列を適用
        transform_mat = torch.tensor(transform_matrix, dtype=torch.float32, device=device)
        xyz_h = torch.cat([xyz, torch.ones(xyz.shape[0], 1, device=device)], dim=1)  # [N, 4]
        xyz_int = (transform_mat @ xyz_h.T).T[:, :3]  # [N, 3] 統合空間の物理座標

        # 統合空間の範囲でフィルタ
        pcr = point_cloud_range['integration']
        mask = ((xyz_int[:, 0] >= pcr[0]) & (xyz_int[:, 0] < pcr[3]) &
                (xyz_int[:, 1] >= pcr[1]) & (xyz_int[:, 1] < pcr[4]) &
                (xyz_int[:, 2] >= pcr[2]) & (xyz_int[:, 2] < pcr[5]))
        xyz_int = xyz_int[mask]
        batch_idx = points_2[:, 0:1][mask].int()

        # 統合空間でvoxel化 (voxelサイズはintegration用)
        voxel_size_t = torch.tensor(voxel_size, dtype=torch.float32, device=device)  # [x, y, z]
        pcr_min = torch.tensor(pcr[:3], dtype=torch.float32, device=device)
        voxel_xyz = torch.floor((xyz_int - pcr_min) / voxel_size_t).int()  # [N, 3]: [x_idx, y_idx, z_idx]

        # spconvの [batch, z, y, x] 形式に変換
        voxel_coords_raw = torch.cat(
            [batch_idx, voxel_xyz[:, 2:3], voxel_xyz[:, 1:2], voxel_xyz[:, 0:1]], dim=1
        )
        voxels_raw = torch.unique(voxel_coords_raw, dim=0)  # 統合空間のvoxel位置

        # === voxel集合のIoUを計算 ===
        set_feat = set(map(tuple, voxels_feat.cpu().numpy().tolist()))
        set_raw  = set(map(tuple, voxels_raw.cpu().numpy().tolist()))

        intersection = len(set_feat & set_raw)
        union        = len(set_feat | set_raw)
        feat_only    = len(set_feat - set_raw)
        raw_only     = len(set_raw  - set_feat)

        print("=" * 60)
        print("[中間特徴量レベルの座標変換 正当性検証]")
        print(f"  Path A (特徴量変換): {len(set_feat)} voxels")
        print(f"  Path B (生点群変換): {len(set_raw)}  voxels")
        print(f"  一致 (Intersection): {intersection}")
        print(f"  Voxel IoU          : {intersection / union:.4f}  ({intersection}/{union})")
        print(f"  特徴量変換のみ     : {feat_only}  ({100*feat_only/max(len(set_feat),1):.1f}%)")
        print(f"  生点群変換のみ     : {raw_only}   ({100*raw_only/max(len(set_raw),1):.1f}%)")
        print("=" * 60)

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
        # zlib_pb_data = zlib.compress(pb_data) # zlib圧縮

        send_prepare_end_time = time.perf_counter() # 送信準備終了時刻
        # print("Finish serialize")

        # print(client_socket.getpeername())
        # print(f"pb_data size: {len(pb_data)}") # zlib圧縮でない場合
        # print(f"zlib size: {len(zlib_pb_data)}") # zlib圧縮の場合

        # # サーバにデータを送信
        # total_chunks = (len(zlib_pb_data) + chunk_size - 1) // chunk_size
        # # num_chunk = int(total_chunks / chunk_size) + 1
        # # print(f"total_chunks: {total_chunks}")
        # # for chunk_index in range(num_chunk):
        # for chunk_index in range(total_chunks):
        #     start = chunk_index * chunk_size
        #     end = (chunk_index + 1) * chunk_size
        #     chunk_data = zlib_pb_data[start:end]
        #     # print(f"chunk_index: {chunk_index}, chunk_size: {len(chunk_data)}")
        #     client_socket.send(chunk_data)
        # client_socket.send(b"END_OF_DATA")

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
        pb_bytes = self._recv_full_message(conn)

        meta = {}
        meta['data_size'] = len(pb_bytes)
        meta['chunks'] = (meta['data_size'] + chunk_size - 1) // chunk_size if meta['data_size'] > 0 else 0

        parse_start = time.perf_counter()
        received_proto = SparseConvTensorProto()
        try:
            received_proto.ParseFromString(pb_bytes)
        except Exception:
            features_np = np.zeros((0, 1), dtype=np.float32)
            indices_np = np.zeros((0, 4), dtype=np.int32)
            spatial_shape = np.array([1, 1, 1], dtype=np.int32)
            batch_size = 1
            features_bytes = 0
            indices_bytes = 0
        else:
            features_np = np.frombuffer(received_proto.features, dtype=np.float32) if received_proto.features else np.zeros((0,), dtype=np.float32)
            indices_np = np.frombuffer(received_proto.indices, dtype=np.int32) if received_proto.indices else np.zeros((0,), dtype=np.int32)
            idx_cols = 4
            if indices_np.size > 0:
                try:
                    indices_np = indices_np.reshape(-1, idx_cols)
                except Exception:
                    indices_np = indices_np.reshape(-1, idx_cols) if indices_np.size > 0 else np.zeros((0, idx_cols), dtype=np.int32)
            else:
                indices_np = np.zeros((0, idx_cols), dtype=np.int32)

            num_points = indices_np.shape[0]
            if num_points > 0 and features_np.size % num_points == 0 and num_points > 0:
                feat_cols = features_np.size // num_points
                try:
                    features_np = features_np.reshape(-1, feat_cols)
                except Exception:
                    features_np = features_np.reshape(-1, 1) if features_np.size > 0 else np.zeros((0,1), dtype=np.float32)
            else:
                features_np = features_np.reshape(-1, 1) if features_np.size > 0 else np.zeros((0,1), dtype=np.float32)

            spatial_shape = np.array(received_proto.shape, dtype=np.int32) if len(received_proto.shape) > 0 else np.array([], dtype=np.int32)
            batch_size = int(received_proto.batch_size) if received_proto.batch_size != 0 else 1

            features_bytes = len(received_proto.features) if received_proto.features else 0
            indices_bytes = len(received_proto.indices) if received_proto.indices else 0

        try:
            needs_infer = (spatial_shape is None) or (hasattr(spatial_shape, 'size') and spatial_shape.size == 0) or (len(spatial_shape) != 3)
        except Exception:
            needs_infer = True

        if needs_infer:
            try:
                if isinstance(indices_np, np.ndarray) and indices_np.size > 0 and indices_np.ndim == 2 and indices_np.shape[1] >= 4:
                    coords = indices_np[:, 1:4]
                    max_coords = coords.max(axis=0)
                    spatial_shape = (max_coords + 1).astype(np.int32)
                else:
                    spatial_shape = np.array([1, 1, 1], dtype=np.int32)
            except Exception:
                spatial_shape = np.array([1, 1, 1], dtype=np.int32)

        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        try:
            features_t = torch.tensor(features_np, device=device)
        except Exception:
            features_t = torch.tensor(np.zeros((0,1), dtype=np.float32), device=device)
        try:
            indices_t = torch.tensor(indices_np, device=device)
        except Exception:
            indices_t = torch.tensor(np.zeros((0,4), dtype=np.int32), device=device)

        if features_t.dim() == 1:
            features_t = features_t.unsqueeze(1)

        reconstructed = spconv.SparseConvTensor(features_t, indices_t, spatial_shape, batch_size)

        parse_end = time.perf_counter()
        meta['deserialize_time_ms'] = (parse_end - parse_start) * 1000.0
        meta['features_bytes'] = int(features_bytes) if 'features_bytes' in locals() else 0
        meta['indices_bytes'] = int(indices_bytes) if 'indices_bytes' in locals() else 0
        meta['other_bytes'] = max(0, meta['data_size'] - (meta.get('features_bytes', 0) + meta.get('indices_bytes', 0)))
        try:
            recv_feat_shape = tuple(features_t.size())
        except Exception:
            recv_feat_shape = (0, 0)
        try:
            indices_shape = tuple(indices_t.size())
        except Exception:
            indices_shape = (0, 0)

        meta['recv_features_shape'] = list(recv_feat_shape)
        meta['indices_shape'] = list(indices_shape)
        try:
            meta['inferred_spatial_shape'] = spatial_shape.tolist() if hasattr(spatial_shape, 'tolist') else list(spatial_shape)
        except Exception:
            meta['inferred_spatial_shape'] = []

        return reconstructed, meta

    def forward(self, conn1, conn2):
        """
        サーバ側 forward: accept 渡し済みのソケット conn1, conn2 を用いて受信→パース→処理→応答を行う
        """
        server_start_time = time.perf_counter()

        # 並列に受信＋パースを実行
        fut1 = self._recv_executor.submit(self._recv_and_parse, conn1)
        fut2 = self._recv_executor.submit(self._recv_and_parse, conn2)

        recon1, meta1 = fut1.result()
        recon2, meta2 = fut2.result()

        end_all_deserialize_time = time.perf_counter()

        batch_dict = {
            "x_conv1_points_1": recon1,
            "x_conv1_points_2": recon2,
            "batch_size": 1
        }
        per_edge_info = {
            'x_conv1_points_1': meta1,
            'x_conv1_points_2': meta2
        }

        integraion_end_time = 0.0

        for i, cur_module in enumerate(self.module_list):
            batch_dict = cur_module(batch_dict)
            if i == 0:
                integraion_end_time = time.perf_counter()

        # 処理完了通知
        try:
            conn1.sendall(b"E")
        except Exception:
            pass
        try:
            conn2.sendall(b"E")
        except Exception:
            pass

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()
            ret_dict = {'loss': loss}
            return ret_dict, tb_dict, disp_dict
        else:
            pred_dicts, recall_dicts = self.post_processing(batch_dict)
            return pred_dicts, recall_dicts, per_edge_info, [server_start_time, end_all_deserialize_time, integraion_end_time]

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
