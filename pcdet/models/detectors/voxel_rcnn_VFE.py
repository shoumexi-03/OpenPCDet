from .detector3d_template import Detector3DTemplate
import time
import pickle
import json
import numpy as np
import msgpack
import torch
import pandas as pd

# from ..model_utils import VFE_pb2


elements = ["voxel_features", "voxel_coords", "batch_size"]


# シリアライズとデシリアライズ時間・サイズを測定用の関数
# # Protobuf用の関数
# def tensor_to_proto_flat(tensor):
#     proto = VFE_pb2.Tensor2D()  # Tensor2Dメッセージを作成
#     proto.values.extend(tensor.flatten().tolist())  # フラット化して追加
#     return proto

# def proto_to_tensor_flat(proto, columns=4):
#     flat_array = np.array(proto.values)
#     rows = flat_array.size // columns
#     return flat_array.reshape((rows, columns))

# def serialize_voxel_data(batch_dict):
#     proto = VFE_pb2.VoxelData()
#     proto.voxel_features.values.extend(batch_dict["voxel_features"].flatten().tolist())
#     proto.voxel_coords.values.extend(batch_dict["voxel_coords"].flatten().tolist())
#     proto.batch_size = batch_dict["batch_size"]
#     return proto.SerializeToString()

# def deserialize_voxel_data(protobuf_data):
#     proto = VFE_pb2.VoxelData()
#     proto.ParseFromString(protobuf_data)
#     return proto

# def convert_numpy_to_serializable(data):
#     """
#     NumPy配列やスカラ値をMessagePackで扱える形式に変換
#     """
#     serializable_data = {}
#     for key, value in data.items():
#         if isinstance(value, np.ndarray):
#             if value.ndim == 0:  # スカラ値の場合
#                 serializable_data[key] = value.item()  # スカラ値に変換
#             else:
#                 serializable_data[key] = value.tolist()  # 配列をリストに変換
#         elif isinstance(value, torch.Tensor):
#             serializable_data[key] = value.cpu().numpy().tolist()  # テンソルをリストに変換
#         else:
#             serializable_data[key] = value  # そのまま使用
#     return serializable_data

# def convert_serialized_to_numpy(data):
#     """
#     MessagePackから復元されたデータをNumPy配列やテンソル形式に変換
#     """
#     restored_data = {}
#     for key, value in data.items():
#         if isinstance(value, list):
#             restored_data[key] = np.array(value, dtype=np.float32)  # リストをNumPy配列に変換
#         elif isinstance(value, (int, float)):  # スカラ値の場合
#             restored_data[key] = np.array(value)  # スカラをNumPy配列に変換
#         else:
#             restored_data[key] = value  # そのまま使用
#     return restored_data

# # シリアライズとデシリアライズ時間・サイズを測定
# def measure_serialization(data):
#     results = []

#     # Pickle
#     start = time.perf_counter()
#     pickle_data = pickle.dumps(data)
#     pickle_serialization_time = time.perf_counter() - start

#     start = time.perf_counter()
#     # pickle.loads(pickle_data)
#     deserialized_pickle_data = pickle.loads(pickle_data)
#     pickle_deserialization_time = time.perf_counter() - start
#     # デシリアライズしたデータが元のデータと一致するか確認
#     for key in data:
#         original = data[key]
#         restored = deserialized_pickle_data[key]

#         if isinstance(original, torch.Tensor):
#             assert torch.equal(original, restored), f"Tensor mismatch in key: {key}"
#         else:
#             assert original == restored, f"Value mismatch in key: {key}"


#     results.append(("Pickle", pickle_serialization_time, pickle_deserialization_time, len(pickle_data)))

#     # MessagePack
#     start = time.perf_counter()
#     serializable_data = convert_numpy_to_serializable(data)
#     # msgpack_data = msgpack.packb(data)
#     msgpack_data = msgpack.packb(serializable_data)
#     msgpack_serialization_time = time.perf_counter() - start

#     start = time.perf_counter()
#     # msgpack.unpackb(msgpack_data)
#     deserialized_msgpack_data = msgpack.unpackb(msgpack_data, raw=False)
#     restored_data = convert_serialized_to_numpy(deserialized_msgpack_data)
#     msgpack_deserialization_time = time.perf_counter() - start
#     # デシリアライズしたデータが元のデータと一致するか確認
#     for key in data:
#         original = data[key]
#         restored = restored_data[key]

#         if isinstance(original, torch.Tensor):
#             # NumPy配列をテンソルに変換して比較
#             if isinstance(restored, np.ndarray):
#                 restored = torch.tensor(restored, dtype=original.dtype)  # NumPy配列をテンソルに変換
#             assert torch.allclose(original.cpu(), restored), f"Mismatch in key: {key}"
#         elif isinstance(original, np.ndarray):
#             # NumPy配列同士の比較
#             assert np.allclose(original, restored), f"Mismatch in key: {key}"
#         else:
#             # それ以外のデータ型は通常の比較
#             assert original == restored, f"Mismatch in key: {key}"

#     results.append(("MessagePack", msgpack_serialization_time, msgpack_deserialization_time, len(msgpack_data)))

#     # Protobuf
#     start = time.perf_counter()
#     protobuf_data = serialize_voxel_data(data)
#     proto_serialization_time = time.perf_counter() - start

#     start = time.perf_counter()
#     deserialized_proto = deserialize_voxel_data(protobuf_data)
#     restore_batch_dict = {
#         "voxel_features": proto_to_tensor_flat(deserialized_proto.voxel_features, columns=4),
#         "voxel_coords": proto_to_tensor_flat(deserialized_proto.voxel_coords, columns=4),
#         "batch_size": deserialized_proto.batch_size
#     }
#     # restored_voxel_features = proto_to_tensor_flat(deserialized_proto.voxel_features, columns=4)
#     # restored_voxel_coords = proto_to_tensor_flat(deserialized_proto.voxel_coords, columns=4)
#     # restored_batch_size = deserialized_proto.batch_size
#     proto_deserialization_time = time.perf_counter() - start
#     # デシリアライズしたデータが元のデータと一致するか確認
#     for key in data:
#         original = data[key]
#         restored = restore_batch_dict[key]

#         if isinstance(original, torch.Tensor):
#             # NumPy配列をテンソルに変換
#             if isinstance(restored, np.ndarray):
#                 restored = torch.tensor(restored, dtype=original.dtype, device=original.device)
#             assert torch.equal(original, restored), f"Tensor mismatch in key: {key}"
#         elif isinstance(original, np.ndarray):
#             # NumPy配列同士の比較
#             assert np.allclose(original, restored), f"Mismatch in key: {key}"
#         else:
#             # その他の型は通常の比較
#             assert original == restored, f"Value mismatch in key: {key}"

#     results.append(("Protobuf", proto_serialization_time, proto_deserialization_time, len(protobuf_data)))

#     return results
# シリアライズとデシリアライズ時間・サイズを測定用の関数はここまで

class VoxelRCNN_VFE_EDGE(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()

    def forward(self, batch_dict, client_socket):
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        # データを送信するために必要なデータのみを抽出
        send_batch_dict = {}
        for element in elements:
            send_batch_dict[element] = batch_dict[element]
            print(element)
            print(batch_dict[element])
            if element != "batch_size":
                #サイズを出力
                print(batch_dict[element].size())
                #値の型を出力
                print(type(batch_dict[element][0][0]))

        # # シリアライズとデシリアライズ時間・サイズを測定用
        # results = measure_serialization(send_batch_dict)
        # df = pd.DataFrame(results, columns=["Method", "Serialization Time (s)", "Deserialization Time (s)", "Data Size (bytes)"])
        # print(df)


        # # send_batch_dict["voxel_features"] = [lst.cpu().numpy().tolist() for lst in batch_dict["voxel_features"]]
        # send_batch_dict["voxel_features"] = batch_dict["voxel_features"].cpu().numpy().tolist()
        # print(send_batch_dict["voxel_features"][0])
        # print(type(send_batch_dict["voxel_features"][0][0]))
        # print(np.array(send_batch_dict["voxel_features"][0][0]).dtype)
        # # send_batch_dict["voxel_features"] = batch_dict["voxel_features"].cpu().detach().numpy().tolist()
        # # send_batch_dict["voxel_coords"] = [lst.cpu().numpy().tolist() for lst in batch_dict["voxel_coords"]]
        # send_batch_dict["voxel_coords"] = batch_dict["voxel_coords"].cpu().numpy().tolist()
        # print(send_batch_dict["voxel_coords"][0])
        # print(type(send_batch_dict["voxel_coords"][0][0]))
        # print(np.array(send_batch_dict["voxel_coords"][0][0]).dtype)
        # # send_batch_dict["voxel_coords"] = batch_dict["voxel_coords"]
        # # send_batch_dict["voxel_coords"] = batch_dict["voxel_coords"].cpu().detach().numpy()
        # send_batch_dict["batch_size"] = batch_dict["batch_size"]
        # print(send_batch_dict["batch_size"])
        # print(np.array(send_batch_dict["batch_size"]).dtype)

        # クライアントからサーバーにデータを送信
        chunk_size = 1024 * 1024

         #data_pkl = pickle.dumps(batch_dict)

        pkl_start_time = time.perf_counter()
        data_pkl = pickle.dumps(send_batch_dict)
        pkl_end_time = time.perf_counter()
        print("pickle: ", data_pkl.__sizeof__())
        print("pickle time: ", pkl_end_time - pkl_start_time)
        
        # json_start_time = time.perf_counter()
        # data_json = json.dumps(send_batch_dict).encode('utf-8')
        # json_end_time = time.perf_counter()
        # print("json: ", data_json.__sizeof__())
        # print("json time: ", json_end_time - json_start_time)

        # msgpack_start_time = time.perf_counter()
        # data_msgpack = msgpack.packb(send_batch_dict)
        # msgpack_end_time = time.perf_counter()
        # print("msgpack: ", data_msgpack.__sizeof__())
        # print("msgpack time: ", msgpack_end_time - msgpack_start_time)

        # send_start_time = time.perf_counter() # 送信開始時刻(送信時間計測用)
        total_chunks = (len(data_pkl) + chunk_size - 1)
        num_chunk = int(total_chunks / chunk_size) + 1
        for chunk_index in range(num_chunk):
            start = chunk_index * chunk_size
            end = (chunk_index + 1) * chunk_size
            chunk_data = data_pkl[start:end]
            client_socket.send(chunk_data)
        client_socket.send(b"END_OF_DATA")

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

        # サーバからクライアントにデータを受信
        received_data = b""
        while True:
            data_chunk = client_socket.recv(chunk_size)
            received_data += data_chunk
            if b"END_OF_DATA" in data_chunk:
                break
        received_data = received_data.replace(b"END_OF_DATA", b"")
        print(received_data.__sizeof__())
        results = pickle.loads(received_data)

        pred_dicts = results[0]
        recall_dicts = results[1]

        # received_data = b""
        # while True:
        #     data_chunk = client_socket.recv(chunk_size)
        #     received_data += data_chunk
        #     if b"END_OF_DATA" in data_chunk:
        #         break
        # received_data = received_data.replace(b"END_OF_DATA", b"")
        # #print(received_data.__sizeof__())
        # pred_dicts = pickle.loads(received_data)

        # client_socket.send(b"Finish pred_dict")

        # received_data = b""
        # while True:
        #     data_chunk = client_socket.recv(chunk_size)
        #     received_data += data_chunk
        #     if b"END_OF_DATA" in data_chunk:
        #         break
        # received_data = received_data.replace(b"END_OF_DATA", b"")
        # #print(received_data.__sizeof__())
        # recall_dicts = pickle.loads(received_data)

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()

            ret_dict = {
                'loss': loss
            }
            return ret_dict, tb_dict, disp_dict
        else:
            #pred_dicts, recall_dicts = self.post_processing(batch_dict)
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


class VoxelRCNN_VFE_SERVER(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()

    def forward(self, client_socket):
        # for cur_module in self.module_list:
        #     batch_dict = cur_module(batch_dict)

        #time_list = []

        # クライアントからデータを受信
        chunk_size = 1024 * 1024
        received_data = b""
        while True:
            data_chunk = client_socket.recv(chunk_size)
            received_data += data_chunk
            if b"END_OF_DATA" in data_chunk:
                break
        received_data = received_data.replace(b"END_OF_DATA", b"")
        # print("クライアントからデータを受信")
        print(received_data.__sizeof__())
        batch_dict = pickle.loads(received_data) # 送信時間計測時はコメントアウト
        # batch_dict = json.loads(received_data)
        # batch_dict = msgpack.unpackb(received_data, raw=False)

        # batch_dict["voxel_features"] = torch.tensor(batch_dict["voxel_features"], device=torch.device("cuda:0"))
        # batch_dict["voxel_coords"] = torch.tensor(batch_dict["voxel_coords"], device=torch.device("cuda:0"))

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

            # 処理したデータをクライアントに送信

            send_results = [pred_dicts, recall_dicts]
            data_pkl = pickle.dumps(send_results)
            print(data_pkl.__sizeof__())

            total_chunks = (len(data_pkl) + chunk_size - 1)
            num_chunk = int(total_chunks / chunk_size) + 1
            for chunk_index in range(num_chunk):
                start = chunk_index * chunk_size
                end = (chunk_index + 1) * chunk_size
                chunk_data = data_pkl[start:end]
                client_socket.send(chunk_data)
            client_socket.send(b"END_OF_DATA")

            # data_pkl = pickle.dumps(pred_dicts)
            # print(data_pkl.__sizeof__())

            # total_chunks = (len(data_pkl) + chunk_size - 1)
            # num_chunk = int(total_chunks / chunk_size) + 1
            # for chunk_index in range(num_chunk):
            #     start = chunk_index * chunk_size
            #     end = (chunk_index + 1) * chunk_size
            #     chunk_data = data_pkl[start:end]
            #     client_socket.send(chunk_data)
            # client_socket.send(b"END_OF_DATA")

            # aiueo = client_socket.recv(chunk_size)

            # data_pkl = pickle.dumps(recall_dicts)
            # # print(data_pkl.__sizeof__())

            # total_chunks = (len(data_pkl) + chunk_size - 1)
            # num_chunk = int(total_chunks / chunk_size) + 1
            # for chunk_index in range(num_chunk):
            #     start = chunk_index * chunk_size
            #     end = (chunk_index + 1) * chunk_size
            #     chunk_data = data_pkl[start:end]
            #     client_socket.send(chunk_data)
            # client_socket.send(b"END_OF_DATA")

            # data_size = received_data.__sizeof__()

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
