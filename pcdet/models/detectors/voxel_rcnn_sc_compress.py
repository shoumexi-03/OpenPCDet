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
import lz4.frame
import snappy
import zlib
# from google.protobuf import descriptor_pb2
# from google.protobuf import message_factory
# import pycuda.driver as cuda
# import pycuda.autoinit
# from pycuda.compiler import SourceModule

elements = [["x_conv1", "batch_size"], ["x_conv2", "batch_size"], ["x_conv2", "x_conv3", "batch_size"], ["x_conv2", "x_conv3", "x_conv4", "batch_size"]]
SPLITTING_POINT = 0


class VoxelRCNN_SC_Compress_Edge(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()

    def forward(self, batch_dict, client_socket):
        print("VoxelRCNN_SC_Edge")

        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        # # データ保存(xconv1のみ)
        # csv_file = open("/home/nogu/data.csv", "w")
        # for i in range(batch_dict["x_conv1"].features.shape[0]):
        #     for j in range(batch_dict["x_conv1"].features.shape[1]):
        #         csv_file.write(str(batch_dict["x_conv1"].features[i, j].item()) + ",")
        #     csv_file.write("\n")
        # csv_file.close()

        new_batch_dict = {}
        for element in elements[SPLITTING_POINT]:
            new_batch_dict[element] = batch_dict[element]

        for key in new_batch_dict.keys():
            print(key)        

        # データ圧縮
        data_pkl = pickle.dumps(new_batch_dict)
        print("data_pkl: {}".format(data_pkl.__sizeof__()))
        pkl_size = data_pkl.__sizeof__()

        # lz4圧縮
        print("lz4")
        compressed_data_lz4 = lz4.frame.compress(pickle.dumps(new_batch_dict))
        print("compressed_data: {}".format(compressed_data_lz4.__sizeof__()))
        lz4_size = compressed_data_lz4.__sizeof__()

        # snappy圧縮
        print("snappy")
        compressed_data_snappy = snappy.compress(pickle.dumps(new_batch_dict))
        print("compressed_data: {}".format(compressed_data_snappy.__sizeof__()))
        snappy_size = compressed_data_snappy.__sizeof__()

        # zlib圧縮
        print("zlib")
        compressed_data_zlib = zlib.compress(pickle.dumps(new_batch_dict))
        print("compressed_data: {}".format(compressed_data_zlib.__sizeof__()))
        zlib_size = compressed_data_zlib.__sizeof__()

        # print(new_batch_dict["x_conv1"].features)
        # print(new_batch_dict["x_conv1"].indices)
        # print(new_batch_dict["x_conv1"].spatial_shape)
        # print(new_batch_dict["x_conv1"].batch_size)

        # print(send_batch_dict)
        # print(send_batch_dict["x_conv1"].features)
        # print(send_batch_dict["x_conv1"].features[0])
        # print(send_batch_dict["x_conv1"].features[1])
        # print(send_batch_dict["x_conv1"].features[39999])
        # print(send_batch_dict["x_conv1"].features.shape)
        # print(send_batch_dict["x_conv1"].indices)
        # print(send_batch_dict["x_conv1"].indices[0])
        # print(send_batch_dict["x_conv1"].spatial_shape)
        # print(send_batch_dict["x_conv1"].batch_size)
        # data_pkl = pickle.dumps(send_batch_dict)
        # print(data_pkl.__sizeof__())

        """
        # データ圧縮
        send_batch_dict = {}
        # send_batch_dict_2 = {}
        for element in elements[SPLITTING_POINT]:
            print(element)
            # "x_conv"を含まない場合はデータ圧縮を行わない
            if "x_conv" not in element:
                send_batch_dict[element] = new_batch_dict[element]
                continue
            # "x_conv"を含む場合はデータ圧縮を行う
            coo_time_start = time.perf_counter()
            # lz4圧縮
            # compressed_data = lz4.frame.compress(new_batch_dict[element].features.cpu().numpy().tobytes())

            # coo_indices, values = to_coordinates(new_batch_dict[element].features)
            # coo_indices, values = to_coordinates_gpu(new_batch_dict[element].features)
            # coo_indices, values = to_coordinates_cuda(new_batch_dict[element].features)
            # coo_indices, values = to_coordinates_a(new_batch_dict[element].features)
            # coo_indices, values = to_coordinates_b(new_batch_dict[element].features)
            # values, indices_flag = extract_nonzero_values_custom_cuda_bit(new_batch_dict[element].features)
            # values, row_indices, col_indices = extract_nonzero_values_custom_cuda(new_batch_dict[element].features)

            # gpubit版
            # for i in range(10):
            #     nonzero_values, indexFlags_result = to_coo_bit(new_batch_dict[element].features)

            # row_indices, col_indices, values = find(new_batch_dict[element].features.cpu())
            feature_data = new_batch_dict[element].features.cpu().detach().numpy()
            packet_format = '!{}f'.format(feature_data.size)
            packet = struct.pack(packet_format, *feature_data.flatten())
            print("packet: {}".format(sys.getsizeof(packet)))
            # row_indices = row_indices.tolist()
            # col_indices = col_indices.tolist()
            # values = values.tolist()
            # coo_indices = [[] for _ in range(new_batch_dict[element].features.shape[0])]
            #同じ列のインデックスをまとめる
            # for row_index, col_index in zip(row_indices, col_indices):
            #     coo_indices[row_index].append(col_index)
            #indicesをbit列に変換
            # coo_indices = to_binary_array(coo_indices, new_batch_dict[element].features.shape)
            #numpy配列に変換
            # coo_indices = [np.array(lst, dtype=np.int8).tolist() for lst in coo_indices]
            #データサイズを出力
            # print("num_coo_indices[0]: {}".format(len(coo_indices[0])))
            # print("acoo_indices[0]: {}".format(sys.getsizeof(acoo_indices[0])))
            # print("acoo_indices[0]: {}".format(acoo_indices[0]))
            # print("bcoo_indices[0]: {}".format(sys.getsizeof(bcoo_indices[0])))
            # print("num_coo_indices[1]: {}".format(len(coo_indices[1])))
            # print("acoo_indices[1]: {}".format(sys.getsizeof(acoo_indices[1])))
            # print("acoo_indices[1]: {}".format(acoo_indices[1]))
            # print("bcoo_indices[1]: {}".format(sys.getsizeof(bcoo_indices[1])))
            # print("acoo_indices: {}".format(sys.getsizeof(acoo_indices)))
            # print("bcoo_indices: {}".format(sys.getsizeof(bcoo_indices)))
            # values = np.array(values).tolist()
            coo_time_end = time.perf_counter()
            print("coo_time: {} [sec]".format(coo_time_end - coo_time_start))
            # print(coo_indices[0])
            # new_features = {"coo_indices": coo_indices, "values": values, "spatial_shape": new_batch_dict[element].spatyial_shape, 
            #                 "batch_size": new_batch_dict[element].batch_size, "shape": new_batch_dict[element].features.shape, "indices": new_batch_dict[element].indices}
            # new_features_numpy = {"coo_indices": coo_indices, #[lst.cpu().numpy().tolist() for lst in coo_indices],
            #                       "values": values, #[lst.cpu().numpy().tolist() for lst in values],
            #                       "spatial_shape": new_batch_dict[element].spatial_shape, 
            #                       "batch_size": new_batch_dict[element].batch_size, 
            #                       "shape": new_batch_dict[element].features.shape, 
            #                       "indices": new_batch_dict[element].indices.cpu().numpy().tolist()}
            # new_features_numpy = {"row_indices": row_indices, #[lst.cpu().numpy().tolist() for lst in coo_indices],
            #                       "coo_indices": col_indices, #[lst.cpu().numpy().tolist() for lst in coo_indices],
            #                       "values": values, #[lst.cpu().numpy().tolist() for lst in values],
            #                       "spatial_shape": new_batch_dict[element].spatial_shape, 
            #                       "batch_size": new_batch_dict[element].batch_size, 
            #                       "shape": new_batch_dict[element].features.shape, 
            #                       "indices": new_batch_dict[element].indices.cpu().numpy().tolist()}
            # new_features_numpy = {"indices_flag": indices_flag, #[lst.cpu().numpy().tolist() for lst in coo_indices],
            #                       "values": values, #[lst.cpu().numpy().tolist() for lst in values],
            #                       "spatial_shape": new_batch_dict[element].spatial_shape, 
            #                       "batch_size": new_batch_dict[element].batch_size, 
            #                       "shape": new_batch_dict[element].features.shape, 
            #                       "indices": new_batch_dict[element].indices.cpu().numpy().tolist()}
            # new_features_numpy = {"indices_flag": indexFlags_result, #[lst.cpu().numpy().tolist() for lst in coo_indices],
            #                       "values": nonzero_values, #[lst.cpu().numpy().tolist() for lst in values],
            #                       "spatial_shape": new_batch_dict[element].spatial_shape, 
            #                       "batch_size": new_batch_dict[element].batch_size, 
            #                       "shape": new_batch_dict[element].features.shape, 
            #                       "indices": new_batch_dict[element].indices.cpu().numpy().tolist()}
            coo_key = "coo_" + element
            send_batch_dict[coo_key] = new_features_numpy
            # send_batch_dict_2[element + "coo_indices"] = [lst.cpu().numpy().tolist() for lst in coo_indices]
            # send_batch_dict_2[element + "values"] = [lst.cpu().numpy().tolist() for lst in values]
            # send_batch_dict_2[element + "spatial_shape"] = new_batch_dict[element].spatial_shape
            # send_batch_dict_2[element + "batch_size"] = new_batch_dict[element].batch_size
            # send_batch_dict_2[element + "shape"] = new_batch_dict[element].features.shape
            # send_batch_dict_2[element + "indices"] = new_batch_dict[element].indices.cpu().numpy().tolist()
        # print(send_batch_dict.__sizeof__())
        # print(send_batch_dict_2.__sizeof__())
        # data_pkl = pickle.dumps(send_batch_dict)
        # print(data_pkl.__sizeof__())       
        """

        # indices, values = to_coordinates(new_batch_dict["x_conv1"].features)
        # new_features = {"indices": indices, "values": values, "spatial_shape": new_batch_dict["x_conv1"].spatial_shape, 
        #                 "batch_size": new_batch_dict["batch_size"], "shape": new_batch_dict["x_conv1"].features.shape}
        # new_send_batch_dict = {}
        # new_send_batch_dict["coordinates"] = new_features
        # new_send_batch_dict["indices"] = new_batch_dict["x_conv1"].indices
        # new_send_batch_dict["batch_size"] = new_batch_dict["batch_size"]
        # print(new_send_batch_dict.__sizeof__())
        # data_pkl = pickle.dumps(new_send_batch_dict)
        # print(data_pkl.__sizeof__())

        #send_batch_dict = new_batch_dict

        # エッジからサーバにデータを送信
        chunk_size = 1024 * 1024

        # # pickle
        # pkl_start_time = time.perf_counter()
        # data_pkl = pickle.dumps(send_batch_dict)
        # # data_pkl = pickle.dumps(new_batch_dict)
        # pkl_end_time = time.perf_counter()
        # print("data_pkl: {}".format(data_pkl.__sizeof__()))
        # coo_pkl_size = data_pkl.__sizeof__()
        # print("pkl_time: {} [sec]".format(pkl_end_time - pkl_start_time))

        # # json
        # json_start_time = time.perf_counter()
        # data_json = json.dumps(send_batch_dict).encode("utf-8")
        # # data_json = json.dumps(new_batch_dict, cls=SparseConvTensorEncoder_JSON).encode("utf-8")
        # json_end_time = time.perf_counter()
        # print("data_json: {}".format(data_json.__sizeof__()))
        # coo_json_size = data_json.__sizeof__()
        # print("json_time: {} [sec]".format(json_end_time - json_start_time))

        # # msgpack
        # msgpack_start_time = time.perf_counter()
        # data_msgpack = msgpack.packb(send_batch_dict)
        # # data_msgpack = msgpack.packb(new_batch_dict, default=SparseConvTensorEncoder_Msgpack.default, use_bin_type=True)
        # msgpack_end_time = time.perf_counter()
        # print("data_msgpack: {}".format(data_msgpack.__sizeof__()))
        # coo_msgpack_size = data_msgpack.__sizeof__()
        # print("msgpack_time: {} [sec]".format(msgpack_end_time - msgpack_start_time))

        # return [pkl_size, json_size, msgpack_size, coo_pkl_size, coo_json_size, coo_msgpack_size]

        # pkl2_start_time = time.perf_counter()
        # data2_pkl = pickle.dumps(send_batch_dict_2)
        # pkl2_end_time = time.perf_counter()
        # print("data2_pkl: {}".format(data2_pkl.__sizeof__()))
        # print("pkl2_time: {} [sec]".format(pkl2_end_time - pkl2_start_time))
        # json2_start_time = time.perf_counter()
        # data2_json = json.dumps(send_batch_dict_2).encode("utf-8")
        # json2_end_time = time.perf_counter()
        # print("data2_json: {}".format(data2_json.__sizeof__()))
        # print("json2_time: {} [sec]".format(json2_end_time - json2_start_time))

        # # サーバからデータ送信開始を受信feature
        # client_socket.recv(chunk_size)

        # send_start_time = time.perf_counter() # 送信開始時刻(送信時間計測用)

        # total_chunks = (len(compressed_data_lz4) + chunk_size - 1)
        # num_chunk = int(total_chunks / chunk_size) + 1
        # for chunk_index in range(num_chunk):
        #     start = chunk_index * chunk_size
        #     end = (chunk_index + 1) * chunk_size
        #     chunk_data = compressed_data_lz4[start:end]
        #     client_socket.send(chunk_data)
        # client_socket.send(b"END_OF_DATA")

        # total_chunks = (len(compressed_data_snappy) + chunk_size - 1)
        # num_chunk = int(total_chunks / chunk_size) + 1
        # for chunk_index in range(num_chunk):
        #     start = chunk_index * chunk_size
        #     end = (chunk_index + 1) * chunk_size
        #     chunk_data = compressed_data_snappy[start:end]
        #     client_socket.send(chunk_data)
        # client_socket.send(b"END_OF_DATA")

        total_chunks = (len(compressed_data_zlib) + chunk_size - 1)
        num_chunk = int(total_chunks / chunk_size) + 1
        for chunk_index in range(num_chunk):
            start = chunk_index * chunk_size
            end = (chunk_index + 1) * chunk_size
            chunk_data = compressed_data_zlib[start:end]
            client_socket.send(chunk_data)
        client_socket.send(b"END_OF_DATA")

        # total_chunks = (len(data_pkl) + chunk_size - 1)
        # num_chunk = int(total_chunks / chunk_size) + 1
        # for chunk_index in range(num_chunk):
        #     start = chunk_index * chunk_size
        #     end = (chunk_index + 1) * chunk_size
        #     chunk_data = data_pkl[start:end]
        #     client_socket.send(chunk_data)
        # client_socket.send(b"END_OF_DATA")

        # total_chunks = (len(data_json) + chunk_size - 1)
        # num_chunk = int(total_chunks / chunk_size) + 1
        # for chunk_index in range(num_chunk):
        #     start = chunk_index * chunk_size
        #     end = (chunk_index + 1) * chunk_size
        #     chunk_data = data_json[start:end]
        #     client_socket.send(chunk_data)
        # client_socket.send(b"END_OF_DATA")

        # total_chunks = (len(data_msgpack) + chunk_size - 1)
        # num_chunk = int(total_chunks / chunk_size) + 1
        # for chunk_index in range(num_chunk):
        #     start = chunk_index * chunk_size
        #     end = (chunk_index + 1) * chunk_size
        #     chunk_data = data_msgpack[start:end]
        #     client_socket.send(chunk_data)
        # client_socket.send(b"END_OF_DATA")

        edge_end_time = time.perf_counter()

        # サーバから送信時間を受信(送信時間計測用)
        # send_elapsed_time_server = client_socket.recv(chunk_size)
        # send_elapsed_time_server = float(send_elapsed_time_server.decode())

        # send_elapsed_time = edge_end_time - send_start_time
        # print("送信時間: {} [sec]".format(send_elapsed_time))
        # print("サーバ側の送信時間: {} [sec]".format(send_elapsed_time_server))
        # return [send_elapsed_time, send_elapsed_time_server]

        # # サーバから送り返されたデータを受信(送信時間計測用)
        # received_data = b""
        # while True:
        #     data_chunk = client_socket.recv(chunk_size)
        #     received_data += data_chunk
        #     if b"END_OF_DATA" in data_chunk:
        #         break
        # received_data = received_data.replace(b"END_OF_DATA", b"")
        # send_end_time = time.perf_counter()
        # send_elapsed_time = send_end_time - send_start_time
        # print("送信時間: {} [sec]".format(send_elapsed_time))
        # return send_elapsed_time

        # サーバからエッジにデータを受信
        received_data = b""
        while True:
            data_chunk = client_socket.recv(chunk_size)
            received_data += data_chunk
            if b"END_OF_DATA" in data_chunk:
                break
        received_data = received_data.replace(b"END_OF_DATA", b"")
        print(received_data.__sizeof__())
        batch_dict = pickle.loads(received_data)

        pred_dicts = batch_dict["pred_dicts"]
        recall_dicts = batch_dict["recall_dicts"]

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()

            ret_dict = {
                'loss': loss
            }
            return ret_dict, tb_dict, disp_dict
        else:
            #pred_dicts, recall_dicts = self.post_processing(batch_dict)
            return pred_dicts, recall_dicts #, edge_end_time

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
    

class VoxelRCNN_SC_Compress_Server(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()

    def forward(self, client_socket):
        print("VoxelRCNN_SC_Server")

        # エッジからサーバにデータを受信
        chunk_size = 1024 * 1024
        received_data = b""

        # # エッジにデータ送信開始を送信
        # client_socket.send(b"START_OF_DATA")

        # send_start_time = time.perf_counter() # 送信開始時刻(送信時間計測用)

        while True:
            data_chunk = client_socket.recv(chunk_size)
            received_data += data_chunk
            if b"END_OF_DATA" in data_chunk:
                break
        received_data = received_data.replace(b"END_OF_DATA", b"")

        # send_end_time = time.perf_counter()
        # send_elapsed_time = send_end_time - send_start_time

        # # エッジに送信時間を送信(送信時間計測用)
        # client_socket.send(str(send_elapsed_time).encode())

        # print("送信時間: {} [sec]".format(send_elapsed_time))
        # return 0

        print(received_data.__sizeof__())
        # coo_batch_dict = pickle.loads(lz4.frame.decompress(received_data))
        # coo_batch_dict = pickle.loads(snappy.decompress(received_data))
        coo_batch_dict = pickle.loads(zlib.decompress(received_data))
        # coo_batch_dict = pickle.loads(received_data) # 送信時間計測時はコメントアウト
        # coo_batch_dict = json.loads(received_data) # 送信時間計測時はコメントアウト
        # coo_batch_dict = msgpack.unpackb(received_data, raw=False) # 送信時間計測時はコメントアウト

        # # エッジにデータを送り返す
        # total_chunks = (len(received_data) + chunk_size - 1)
        # num_chunk = int(total_chunks / chunk_size) + 1
        # for chunk_index in range(num_chunk):
        #     start = chunk_index * chunk_size
        #     end = (chunk_index + 1) * chunk_size
        #     chunk_data = received_data[start:end]
        #     client_socket.send(chunk_data)
        # client_socket.send(b"END_OF_DATA")
        # return 0

        # データ復元
        # coo_batch_dict = send_batch_dict
        batch_dict = {}
        # 辞書のキーに"coo_x_conv"が含まれている場合はデータ復元を行う
        for key in coo_batch_dict.keys():
            print(key)
            if "coo_x_conv" in key: #変換あり
                # データ復元
                # new_features = to_features(coo_batch_dict[key])
                # new_features = to_sparse_matrix_custom_cuda(coo_batch_dict[key]["values"], coo_batch_dict[key]["row_indices"], coo_batch_dict[key]["coo_indices"], coo_batch_dict[key]["shape"])
                # new_features = rebuild_array(coo_batch_dict[key]["values"], coo_batch_dict[key]["indices"], coo_batch_dict[key]["shape"])
                # データ復元(bit列を疎行列に変換)
                # new_features = to_sparse_matrix(coo_batch_dict[key]["coo_indices"], coo_batch_dict[key]["values"], coo_batch_dict[key]["shape"])
                # 辞書のキーを"x_conv"に変更
                new_key = key.replace("coo_", "")
                # batch_dict[new_key] = coo_batch_dict[key]
                batch_dict[new_key] = spconv.SparseConvTensor(features=torch.tensor(new_features, device="cuda"),
                                                              indices=torch.tensor(np.array(coo_batch_dict[key]["indices"]), dtype=torch.int32, device="cuda"), 
                                                              spatial_shape=coo_batch_dict[key]["spatial_shape"],
                                                              batch_size=coo_batch_dict[key]["batch_size"])
            # if "x_conv" in key: #変換なし
                # batch_dict[key] = spconv.SparseConvTensor(features=torch.tensor(np.array(coo_batch_dict[key]["features"]), dtype=torch.float32, device="cuda"),
                #                                               indices=torch.tensor(np.array(coo_batch_dict[key]["indices"]), dtype=torch.int32, device="cuda"), 
                #                                               spatial_shape=coo_batch_dict[key]["spatial_shape"],
                #                                               batch_size=coo_batch_dict[key]["batch_size"])
            else:
                batch_dict[key] = coo_batch_dict[key]

        # new_features = to_features(send_batch_dict["coordinates"])
        # new_x_conv1 = spconv.SparseConvTensor(features=new_features, indices=new_send_batch_dict["indices"], spatial_shape=new_send_batch_dict["coordinates"]["spatial_shape"], batch_size=new_send_batch_dict["coordinates"]["batch_size"])
        # new_batch_dict = {"x_conv1": new_x_conv1, "batch_size": new_send_batch_dict["batch_size"]}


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

            # サーバからエッジにデータを送信
            send_batch_dict = {}
            send_batch_dict["pred_dicts"] = pred_dicts
            send_batch_dict["recall_dicts"] = recall_dicts

            data_pkl = pickle.dumps(send_batch_dict)
            print(data_pkl.__sizeof__())

            total_chunks = (len(data_pkl) + chunk_size - 1)
            num_chunk = int(total_chunks / chunk_size) + 1
            for chunk_index in range(num_chunk):
                start = chunk_index * chunk_size
                end = (chunk_index + 1) * chunk_size
                chunk_data = data_pkl[start:end]
                client_socket.send(chunk_data)
            client_socket.send(b"END_OF_DATA")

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
