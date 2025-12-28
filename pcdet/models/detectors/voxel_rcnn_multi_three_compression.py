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

class VoxelRCNN_Multi_Three_Compression(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()

    def forward(self, batch_dict):
        # print("VoxelRCNN_Multi")
        # print(batch_dict)
        # print("points_1", batch_dict["points_1"].shape)
        # print("points_2", batch_dict["points_2"].shape)
        for cur_module in self.module_list:
            if hasattr(cur_module, 'model_cfg'):
                current_module_name = cur_module.model_cfg.NAME
                # print(f"Current module: {current_module_name}")

                # # Decompression_で始まるモジュール名なら処理を停止
                # if current_module_name.startswith("Decompression"):
                #     print(f"{current_module_name}まで到達、処理を停止")
                #     break

                # Integration_で始まるモジュール名なら処理を停止
                # if current_module_name.startswith("Integration_"):
                #     print(f"{current_module_name}まで到達、処理を停止")
                #     break
            
            batch_dict = cur_module(batch_dict)

        # # int8圧縮
        # from ..integration import compression

        # # 圧縮を行うかどうかは環境変数で制御します。デフォルトでは無効（圧縮をスキップ）にしておき、
        # # 検証用のコントロール実験を容易にします。圧縮を有効にするには環境変数 PCDET_INT8=1 を設定してください。
        # do_int8 = os.environ.get('PCDET_INT8', '0') == '1'

        # if do_int8:
        #     # 圧縮対象キーをすべて圧縮する
        #     batch_dict = compression.compress_batch_dict(batch_dict, key_candidates)

        #     # ここでは一旦圧縮->復元の流れを呼び出して動作確認できるようにする
        #     # （後で送信部分などに置き換えてください）
        #     # batch_dict = compression.decompress_batch_dict(batch_dict, key_candidates)
        #     # Decompress indices on GPU when CUDA is available so spconv ops work
        #     device = torch.device('cuda') if torch.cuda.is_available() else None
        #     batch_dict = compression.decompress_batch_dict(batch_dict, key_candidates, device=device)
        # else:
        #     # デバッグ用: 圧縮をスキップ
        #     pass

        # print("Finish compression")

        # # Decompression_で始まるモジュール以降の処理
        # decompression_found = False
        # integration_found = False
        # for cur_module in self.module_list:
        #     if hasattr(cur_module, 'model_cfg'):
        #         current_module_name = cur_module.model_cfg.NAME

        #         # # Decompression_で始まるモジュールを見つけたらフラグを立てる
        #         # if current_module_name.startswith("Decompression"):
        #         #     decompression_found = True

        #         # # Decompression_以降のモジュールのみ処理
        #         # if decompression_found:
        #         #     print(f"Decompression以降の処理: {current_module_name}")
        #         #     batch_dict = cur_module(batch_dict)

        #         # Integration_で始まるモジュールを見つけたらフラグを立てる
        #         if current_module_name.startswith("Integration_"):
        #             integration_found = True

        #         # Integration_以降のモジュールのみ処理
        #         if integration_found:
        #             print(f"Integration以降の処理: {current_module_name}")
        #             batch_dict = cur_module(batch_dict)

        # for i, cur_module in enumerate(self.module_list):
        #     if i < 4:
        #         batch_dict = cur_module(batch_dict)
        #     else:
        #         break

        # send_data = batch_dict["x_conv1_points_1"]
        # # send_data = batch_dict["x_conv1_points_2"]
        # # 複数のシリアライズ手法を試す
        # # Pickle
        # print("Pickle")
        # start_pickle = time.perf_counter()
        # pickle_data = pickle.dumps(send_data, protocol=pickle.HIGHEST_PROTOCOL)
        # zlib_pickle_data = zlib.compress(pickle_data)
        # end_pickle = time.perf_counter()
        # print(f"serialize time: {end_pickle - start_pickle}")
        # print(f"size: {len(pickle_data)}")
        # print(f"zlib size: {len(zlib_pickle_data)}")
        # start_pickle = time.perf_counter()
        # # received_data = pickle.loads(pickle_data)
        # received_data = pickle.loads(zlib.decompress(zlib_pickle_data))
        # end_pickle = time.perf_counter()
        # print(f"deserialize time: {end_pickle - start_pickle}")

        # # Protocol Buffers
        # print("Protocol Buffers")
        # start_pb = time.perf_counter()
        # pb_data = SparseConvTensorProto(
        #     features=send_data.features.cpu().numpy().astype(np.float32).tobytes(),
        #     indices=send_data.indices.cpu().numpy().astype(np.int32).tobytes(),
        #     shape=np.array(send_data.spatial_shape).astype(np.int32).tolist(),
        #     batch_size=send_data.batch_size
        # ).SerializeToString()
        # zlib_pb_data = zlib.compress(pb_data)
        # end_pb = time.perf_counter()
        # print(f"serialize time: {end_pb - start_pb}")
        # print(f"size: {len(pb_data)}")
        # print(f"zlib size: {len(zlib_pb_data)}")
        # start_pb = time.perf_counter()
        # received_data = SparseConvTensorProto()
        # # received_data.ParseFromString(pb_data)
        # received_data.ParseFromString(zlib.decompress(zlib_pb_data))
        # features = np.frombuffer(received_data.features, dtype=np.float32).reshape(-1, 4) # featuresのtype
        # indices = torch.tensor(np.frombuffer(received_data.indices, dtype=np.int32).reshape(-1, 4))
        # spatial_shape = np.array(received_data.shape, dtype=np.int32)
        # batch_size = received_data.batch_size
        # x_conv1_points = spconv.SparseConvTensor(features, indices, spatial_shape, batch_size)
        # end_pb = time.perf_counter()
        # print(f"deserialize time: {end_pb - start_pb}")

        # # MessagePack
        # print("MessagePack")
        # start_msgpack = time.perf_counter()
        # msgpack_data = msgpack.packb({
        #     "features": send_data.features.cpu().numpy().astype(np.float32).tobytes(),
        #     "indices": send_data.indices.cpu().numpy().astype(np.int32).tobytes(),
        #     "shape": np.array(send_data.spatial_shape).astype(np.int32).tolist(),
        #     "batch_size": send_data.batch_size
        # }, use_bin_type=True)
        # zlib_msgpack_data = zlib.compress(msgpack_data)
        # end_msgpack = time.perf_counter()
        # print(f"serialize time: {end_msgpack - start_msgpack}")
        # print(f"size: {len(msgpack_data)}")
        # print(f"zlib size: {len(zlib_msgpack_data)}")
        # start_msgpack = time.perf_counter()
        # # received_data = msgpack.unpackb(msgpack_data, raw=False)
        # received_data = msgpack.unpackb(zlib.decompress(zlib_msgpack_data), raw=False)
        # features = np.frombuffer(received_data["features"], dtype=np.float32).reshape(-1, 4)
        # indices = torch.tensor(np.frombuffer(received_data["indices"], dtype=np.int32).reshape(-1, 4))
        # spatial_shape = np.array(received_data["shape"], dtype=np.int32)
        # batch_size = received_data["batch_size"]
        # x_conv1_points = spconv.SparseConvTensor(features, indices, spatial_shape, batch_size)
        # end_msgpack = time.perf_counter()
        # print(f"deseriarize time: {end_msgpack - start_msgpack}")

        # for i, cur_module in enumerate(self.module_list):
        #     if i >= 4:
        #         batch_dict = cur_module(batch_dict)
        #     else:
        #         continue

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
