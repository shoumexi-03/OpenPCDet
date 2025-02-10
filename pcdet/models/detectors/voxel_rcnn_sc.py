from .detector3d_template import Detector3DTemplate
import time
import pickle
import numpy as np
from ...utils.spconv_utils import replace_feature, spconv
import torch
import json
from numba import cuda
from scipy.sparse import find
import msgpack
import sys
import struct
# from google.protobuf import descriptor_pb2
# from google.protobuf import message_factory
# import pycuda.driver as cuda
# import pycuda.autoinit
# from pycuda.compiler import SourceModule

# elements = [["x_conv1", "batch_size"], ["x_conv2", "batch_size"], ["x_conv2", "x_conv3", "batch_size"], ["x_conv2", "x_conv3", "x_conv4", "batch_size"]]
# SPLITTING_POINT = 1

elements = {
    "VFE": ["voxel_features", "voxel_coords", "batch_size"],
    "conv1" : ["x_conv1", "batch_size"],
    "conv2" : ["x_conv2", "batch_size"],
    "conv3" : ["x_conv2", "x_conv3", "batch_size"],
    "conv4" : ["x_conv2", "x_conv3", "x_conv4", "batch_size"]
}
# chunk_size = 1024 * 1024
chunk_size = 1024 * 64

class VoxelRCNN_SC_Edge(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()
        self.splitting_point = model_cfg.SPLITTING_POINT

    def forward(self, batch_dict, client_socket):
        # print("VoxelRCNN_SC_Edge")

        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        send_prepare_start_time = time.perf_counter() # 送信準備開始時刻

        send_batch_dict = {}
        for element in elements[self.splitting_point]:
            send_batch_dict[element] = batch_dict[element]
            # if element != "batch_size":
                # print(element)
                # print(batch_dict[element])
                # print(batch_dict[element].size())

        # エッジからサーバにデータを送信

        # pickle
        # pkl_start_time = time.perf_counter()
        # data_pkl = pickle.dumps(send_batch_dict)
        # pkl4_start_time = time.perf_counter()
        # data_pkl = pickle.dumps(send_batch_dict, protocol=4)
        # pkl4_end_time = time.perf_counter()
        # print("data_pkl(4): {}".format(len(data_pkl)))
        # print("pkl4_time: {} [sec]".format(pkl4_end_time - pkl4_start_time))

        # pkl5_start_time = time.perf_counter()
        data_pkl = pickle.dumps(send_batch_dict, protocol=5)
        # pkl5_end_time = time.perf_counter()
        # print("data_pkl(5): {}".format(len(data_pkl)))
        # print("pkl5_time: {} [sec]".format(pkl5_end_time - pkl5_start_time))
        # data_pkl = pickle.dumps(new_batch_dict)
        # pkl_end_time = time.perf_counter()
        # print("data_pkl: {}".format(data_pkl.__sizeof__()))
        # print("pkl_time: {} [sec]".format(pkl_end_time - pkl_start_time))

        send_prepare_end_time = time.perf_counter() # 送信準備終了時刻

        # データ送信
        # send_start_time = time.perf_counter() # 送信開始時刻
        # send_start_time = time.time() # 送信開始時刻(サーバの時刻と合わせるためtime.time()を使用)

        total_chunks = (len(data_pkl) + chunk_size - 1)
        num_chunk = int(total_chunks / chunk_size) + 1
        for chunk_index in range(num_chunk):
            start = chunk_index * chunk_size
            end = (chunk_index + 1) * chunk_size
            chunk_data = data_pkl[start:end]
            client_socket.send(chunk_data)
        client_socket.send(b"END_OF_DATA")

        send_end_time = time.perf_counter() # エッジ処理終了時刻

        # サーバから処理が終了したことを受信し、時刻を取得
        end_notify = client_socket.recv(1)
        if end_notify == b"E":
            edge_end_time = time.perf_counter()

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()

            ret_dict = {
                'loss': loss
            }
            return ret_dict, tb_dict, disp_dict
        else:
            #pred_dicts, recall_dicts = self.post_processing(batch_dict)
            # return pred_dicts, recall_dicts, [send_prepare_start_time, send_prepare_end_time, send_start_time, edge_end_time, receive_end_time, end_time]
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
    

class VoxelRCNN_SC_Server(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()

    def forward(self, client_socket):
        # print("VoxelRCNN_SC_Server")

        # エッジからサーバにデータを受信
        received_data = b""

        while True:
            data_chunk = client_socket.recv(chunk_size)
            received_data += data_chunk
            if b"END_OF_DATA" in data_chunk:
                break

        # receive_end_time = time.time() # 受信終了時刻(エッジの時刻と合わせるためtime.time()を使用)
        start_deserialize_time = time.perf_counter() # デシリアライズ開始時刻
        print("deserialize start")

        received_data = received_data.replace(b"END_OF_DATA", b"")

        # # エッジに送信時間を送信(送信時間計測用)
        # client_socket.send(str(send_elapsed_time).encode())

        # print("送信時間: {} [sec]".format(send_elapsed_time))
        # return 0

        # print(received_data.__sizeof__())
        batch_dict = pickle.loads(received_data)

        end_deserialize_time = time.perf_counter() # デシリアライズ終了時刻
        print("deserialize end")

        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()

            ret_dict = {
                'loss': loss
            }
            return ret_dict, tb_dict, disp_dict
        else:
            pred_dicts, recall_dicts = self.post_processing(batch_dict)

            # return pred_dicts, recall_dicts
            return pred_dicts, recall_dicts, [start_deserialize_time, end_deserialize_time], len(received_data)
        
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
