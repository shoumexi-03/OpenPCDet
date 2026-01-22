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

class VoxelRCNN_Multi_Inputs(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()

    def forward(self, batch_dict):
        for i, cur_module in enumerate(self.module_list):
            batch_dict = cur_module(batch_dict)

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
