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

elements = [["x_conv1", "batch_size"], ["x_conv2", "batch_size"], ["x_conv2", "x_conv3", "batch_size"], ["x_conv2", "x_conv3", "x_conv4", "batch_size"]]
SPLITTING_POINT = 1


@cuda.jit
def extract_nonzero_kernel_shared(array_2d, output, global_count, indexFlags):
    TILE_WIDTH = 32  
    TILE_HEIGHT = 16  
    shared_values = cuda.shared.array((TILE_HEIGHT, TILE_WIDTH), dtype=array_2d.dtype)

    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    bx = cuda.blockIdx.x * TILE_WIDTH
    by = cuda.blockIdx.y * TILE_HEIGHT

    row = by + ty
    col = bx + tx

    if row < array_2d.shape[0] and col < array_2d.shape[1]:

        shared_values[ty, tx] = array_2d[row, col]
    else:
        shared_values[ty, tx] = 0
    cuda.syncthreads()

    value = shared_values[ty, tx]
    if value != 0.0:
        loc = cuda.atomic.add(global_count, 0, 1)
        if loc < output.size:
            output[loc] = value
        flag = 1 << (col % 16)
        cuda.atomic.or_(indexFlags, row * array_2d.shape[1] // 16 + col // 16, flag)

    cuda.syncthreads()
    #if cuda.threadIdx.x == 0 and cuda.threadIdx.y == 0:
    #    cuda.atomic.add(global_count, 0, shared_nonzero_count[0])


def to_coo_bit(array_2d):
    rows = array_2d.shape[0]
    cols = array_2d.shape[1]
    output_host = np.zeros(rows * cols, dtype=np.float32) 
    global_count_host = np.array([0], dtype=np.int32) 
    indexFlags_host = np.zeros((rows * cols) // 16 + 1, dtype=np.uint32)

    d_array_2d = cuda.to_device(array_2d)
    d_output = cuda.to_device(output_host)
    d_global_count = cuda.to_device(global_count_host)
    d_indexFlags = cuda.to_device(indexFlags_host)

    threads_per_block = (32, cols)
    blocks_per_grid_x = int(np.ceil(cols / 32))
    blocks_per_grid_y = int(np.ceil(rows / 8))
    blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y)

    extract_nonzero_kernel_shared[blocks_per_grid, threads_per_block](d_array_2d, d_output, d_global_count, d_indexFlags)

    nonzero_values = d_output.copy_to_host()
    nonzero_count = d_global_count.copy_to_host()[0]
    indexFlags_result = d_indexFlags.copy_to_host()
    # nonzero_values = d_output.copy_to_host().tolist()
    # nonzero_count = d_global_count.copy_to_host()[0]
    # indexFlags_result = d_indexFlags.copy_to_host().tolist()
    print(nonzero_values[:11])
    print(indexFlags_result[:11])

    return nonzero_values, indexFlags_result


@cuda.jit
def rebuild_array_kernel(output, values, indexFlags, original_shape, global_count):
    TILE_WIDTH = 32  
    TILE_HEIGHT = 16  

    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    bx = cuda.blockIdx.x * TILE_WIDTH
    by = cuda.blockIdx.y * TILE_HEIGHT

    row = by + ty
    col = bx + tx

    if row < original_shape[0] and col < original_shape[1]:
        flag = 1 << (col % 16)
        if cuda.atomic.and_(indexFlags[row], col // 16, flag) != 0:
            loc = cuda.atomic.add(global_count, 0, 1)
            output[row, col] = values[loc]

def rebuild_array(nonzero_values, indexFlags, original_shape):
    rows, cols = original_shape
    output = np.zeros(original_shape, dtype=nonzero_values.dtype)

    d_nonzero_values = cuda.to_device(nonzero_values)
    d_indexFlags = cuda.to_device(indexFlags)
    d_output = cuda.to_device(output)
    d_original_shape = cuda.to_device(original_shape)
    d_global_count = cuda.to_device(np.array([0], dtype=np.int32))

    threads_per_block = (32, cols)
    blocks_per_grid_x = int(np.ceil(cols / 32))
    blocks_per_grid_y = int(np.ceil(rows / 8))
    blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y)

    rebuild_array_kernel[blocks_per_grid, threads_per_block](d_output, d_nonzero_values, d_indexFlags, d_original_shape, d_global_count)

    return d_output.copy_to_host()


@cuda.jit
def extract_nonzero_kernel_bit(input_array, output_values, row_flags, col_flags, count):
    row, col = cuda.grid(2)
    if row < input_array.shape[0] and col < input_array.shape[1]:
        if input_array[row, col] != 0.0:
            loc = cuda.atomic.add(count, 0, 1)
            output_values[loc] = input_array[row, col]
            row_flag = 1 << (row % 16)
            col_flag = 1 << (col % 16)
            cuda.atomic.or_(row_flags, row // 16, row_flag)
            cuda.atomic.or_(col_flags, col // 16, col_flag)

def extract_nonzero_values_custom_cuda_bit(input_array):
    rows, cols = input_array.shape
    size = rows * cols

    # 入力配列をデバイスに転送
    d_input_array = cuda.to_device(input_array)

    # デバイス用の配列を確保
    d_output_values = cuda.device_array(size, dtype=np.float32)
    d_row_flags = cuda.device_array((rows + 15) // 16, dtype=np.uint16)
    d_col_flags = cuda.device_array((cols + 15) // 16, dtype=np.uint16)
    d_count = cuda.device_array(1, dtype=np.int32)

    # 初期状態でflagsを0に設定
    # cuda.device_array_fill(d_row_flags, 0)
    # cuda.device_array_fill(d_col_flags, 0)
    d_row_flags[0] = 0
    d_col_flags[0] = 0 

    # カーネルの起動パラメータを設定
    threads_per_block = (16, 16)
    blocks_per_grid_x = (rows + threads_per_block[0] - 1) // threads_per_block[0]
    blocks_per_grid_y = (cols + threads_per_block[1] - 1) // threads_per_block[1]
    blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y)

    # カーネルを起動
    extract_nonzero_kernel_bit[blocks_per_grid, threads_per_block](d_input_array, d_output_values, d_row_flags, d_col_flags, d_count)

    # 結果をホストにコピー
    count = d_count.copy_to_host()[0]
    output_values = d_output_values.copy_to_host()[:count].tolist()
    row_flags = d_row_flags.copy_to_host().tolist()
    col_flags = d_col_flags.copy_to_host().tolist()

    return output_values, row_flags, col_flags



#gpu
@cuda.jit
def extract_nonzero_kernel(array_2d, nonzero_values, row_indices, col_indices, count):
    row, col = cuda.grid(2)
    if row < array_2d.shape[0] and col < array_2d.shape[1]:
        if array_2d[row, col] != 0:
            idx = cuda.atomic.add(count, 0, 1) # 
            if idx < nonzero_values.size: # 
                nonzero_values[idx] = array_2d[row, col]
                row_indices[idx] = row
                col_indices[idx] = col

def extract_nonzero_values_custom_cuda(array_2d):
    rows, cols = array_2d.shape
    estimated_nonzeros = array_2d.size # 

    # 
    d_array_2d = cuda.to_device(array_2d)
    # d_nonzero_values = cuda.device_array(estimated_nonzeros, dtype=array_2d.dtype)
    # d_nonzero_values = cuda.device_array(estimated_nonzeros, dtype=np.float32)
    # d_row_indices = cuda.device_array(estimated_nonzeros, dtype=np.int32)
    # d_col_indices = cuda.device_array(estimated_nonzeros, dtype=np.int32)
    d_nonzero_values = cuda.device_array(rows*cols, dtype=np.float32)
    d_row_indices = cuda.device_array(rows*cols, dtype=np.int32)
    d_col_indices = cuda.device_array(rows*cols, dtype=np.int32)
    d_count = cuda.device_array(1, dtype=np.int32)

    # 
    threadsperblock = (16, 16)
    blockspergrid_x = int(np.ceil(rows / threadsperblock[0]))
    blockspergrid_y = int(np.ceil(cols / threadsperblock[1]))
    blockspergrid = (blockspergrid_x, blockspergrid_y)

    # 
    extract_nonzero_kernel[blockspergrid, threadsperblock](d_array_2d, d_nonzero_values, d_row_indices, d_col_indices, d_count)

    # 
    count = d_count.copy_to_host()[0]
    # nonzero_values = d_nonzero_values.copy_to_host()[:count]
    # row_indices = d_row_indices.copy_to_host()[:count]
    # col_indices = d_col_indices.copy_to_host()[:count]
    nonzero_values = d_nonzero_values.copy_to_host()[:count].tolist()
    row_indices = d_row_indices.copy_to_host()[:count].tolist()
    col_indices = d_col_indices.copy_to_host()[:count].tolist()

    return nonzero_values, row_indices, col_indices


# values, row_indices, col_indicesから疎行列を作成する関数
def to_sparse_matrix_custom_cuda(values, row_indices, col_indices, shape):
    sparse_matrix = torch.zeros(shape, device="cuda")
    for i in range(len(values)):
        sparse_matrix[row_indices[i], col_indices[i]] = torch.tensor(values[i])
    return sparse_matrix


# SparseConvTensorを含む辞書型のデータをJSONに変換するためのクラス
class SparseConvTensorEncoder_JSON(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, spconv.SparseConvTensor):
            return {
                "features": obj.features.tolist(),
                "indices": obj.indices.tolist(),
                "spatial_shape": obj.spatial_shape,
                "batch_size": obj.batch_size
            }
        return super().default(obj)
    

# SparseConvTensorを含む辞書型のデータをmsgpackに変換するためのクラス
class SparseConvTensorEncoder_Msgpack:
    @classmethod
    def default(cls, obj):
        if isinstance(obj, spconv.SparseConvTensor):
            return {
                "features": obj.features.tolist(),
                "indices": obj.indices.tolist(),
                "spatial_shape": obj.spatial_shape,
                "batch_size": obj.batch_size
            }
        return msgpack.ExtType(0, msgpack.packb(obj))
    

# インデックス配列をbit列に変換する関数
def to_binary_array(indices_list, shape):
    # binary_array = []

    # for indices in indices_list:
    #     bit_array = [1 if i in indices else 0 for i in range(max(indices) + 1)]
    #     byte_array = bytearray()
    #     for i in range(0, len(bit_array), 8):
    #         byte = 0
    #         for j in range(8):
    #             if i + j < len(bit_array):
    #                 byte |= (bit_array[i + j] << (7 - j))
    #         byte_array.append(byte)
    #     binary_array.append(byte_array)

    binary_array = []

    for indices in indices_list:
        # binary_representation = '0' * max(indices)  # 0で初期化されたバイナリ表現を作成
        binary_representation = '0' * shape[1]  # 0で初期化されたバイナリ表現を作成

        for index in indices:
            # binary_representation = binary_representation[:shape[1] - index - 1] + '1' + binary_representation[shape[1] - index:]  # 1に置き換え
            binary_representation = binary_representation[:index] + '1' + binary_representation[index + 1:]  # 1に置き換え
            # 端の0を削除
            # 逆順にする
            # binary_representation = binary_representation[::-1]
        binary_representation = binary_representation.lstrip('0')
        binary_array.append(int(binary_representation, 2))
    
    return binary_array

# bit列と値配列から疎行列を作成する関数(値配列は1次元配列)
def to_sparse_matrix(bit_array, values, shape):
    sparse_matrix = torch.zeros(shape, device="cuda")
    value_index = 0
    for i, bit_row in enumerate(bit_array):
        binary_representation = bin(bit_row)[2:].zfill(shape[1])
        if i == 0:
            print(binary_representation)
        for j in range(shape[1]):
            if binary_representation[j] == '1':
                sparse_matrix[i, j] = torch.tensor(values[value_index])
                value_index += 1
            
    return sparse_matrix


import torch
from typing import List

def to_coordinates_b(features):
    # Convert features to a PyTorch tensor and move it to the GPU
    # features_tensor = torch.tensor(features).cuda()
    # features_tensor = torch.tensor(features).clone().detach().cuda()
    # features_tensor = features.clone().detach().cuda()
    features_tensor = features

    # Number of threads per block
    threads_per_block = 5000

    # Number of blocks
    num_blocks = (features.shape[0] + threads_per_block - 1) // threads_per_block

    # Initialize lists to store indices and values
    indices_list = []
    values_list = []

    # CUDA kernel for parallel processing
    @torch.jit.script
    def process_row(row):
        row_indices = []
        row_values = []
        for i, feature in enumerate(row):
            if feature != 0.0:
                row_indices.append(torch.tensor(i))
                row_values.append(feature)
        # indices_list.append(torch.cat(row_indices))
        # values_list.append(row_values)
        return row_indices, row_values

    # Launch CUDA kernel for each block
    for block_idx in range(num_blocks):
        start_idx = block_idx * threads_per_block
        end_idx = min((block_idx + 1) * threads_per_block, features.shape[0])
        features_block = features_tensor[start_idx:end_idx, :]
        
        # Launch CUDA kernel for each row in the block
        for row_idx in range(features_block.shape[0]):
            if row_idx % 1000 == 0:
                print("block_idx: {}, row_idx: {}".format(block_idx, row_idx))
            # process_row(torch.Tensor(features_block[row_idx]), indices_list, values_list)
            row_indices, row_values = process_row(torch.Tensor(features_block[row_idx]))
            indices_list.append(torch.stack(row_indices))
            # values_list.append(torch.stack(row_values))
            values_list.extend(torch.stack(row_values))

        values_list = [torch.tensor(row, dtype=torch.float32).cuda() for row in values_list]

    return indices_list, values_list



def to_coordinates_a(features):
    indices = []  # 非ゼロ要素のインデックス
    values = []   # 非ゼロ要素の値

    for row in features:
        row_indices = torch.nonzero(row, as_tuple=False).view(-1)
        row_values = torch.masked_select(torch.tensor(row, dtype=torch.float32, device='cuda'), row_indices)
        indices.append(row_indices)
        values.append(row_values)

    return indices, values
    

import torch.cuda
from concurrent.futures import ThreadPoolExecutor

# # CUDAカーネル
# @torch.jit.script
# def process_row_kernel(row):
#     row_indices = []
#     row_values = []
#     for i, feature in enumerate(row):
#         if feature != 0.0:
#             row_indices.append(i)
#             row_values.append(feature)
#     return row_indices, torch.tensor(row_values, device='cuda', dtype=torch.float32)

# def to_coordinates_cuda(features):
#     # def process_row(row):
#     #     row_indices = []
#     #     row_values = []
#     #     for i, feature in enumerate(row):
#     #         if feature != 0.0:
#     #             row_indices.append(i)
#     #             row_values.append(feature)
#     #     return row_indices, torch.cuda.FloatTensor(row_values)

#     indices = []
#     values = []

#     with ThreadPoolExecutor() as executor:
#         results = list(executor.map(process_row_kernel, features))

#     for row_indices, row_values in results:
#         indices.append(row_indices)
#         values.append(row_values)

#     return indices, values


@cuda.jit
def process_row_gpu(features, indices, values):
    row, col = cuda.grid(2)
    
    if row < features.shape[0] and col < features.shape[1]:
        feature = features[row, col]
        
        if feature != 0.0:
            # indices[row].append(col)
            # values[row].append(feature)
            index = indices[row].size
            indices[row, index] = col
            values[row, index] = feature

def to_coordinates_gpu(features):
    # features_np = np.array(features)
    # indices_np = np.zeros_like(features_np, dtype=np.int8)
    # values_np = np.zeros_like(features_np, dtype=np.float_)    

    features = features.clone().detach().cuda() # CUDAデバイス上のテンソルをホストメモリにコピー
    features_np = features.cpu().numpy()  # Numpy配列に変換

    indices_np = []
    values_np = []

    threads_per_block = (1000, 1)
    blocks_per_grid_x = (features_np.shape[0] + threads_per_block[0] - 1) // threads_per_block[0]
    blocks_per_grid_y = (features_np.shape[1] + threads_per_block[1] - 1) // threads_per_block[1]
    blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y)
    print("blocks_per_grid: {}".format(blocks_per_grid))

    with cuda.defer_cleanup():
        d_features = cuda.to_device(features_np)
        # d_indices = cuda.to_device(indices_np)
        # d_values = cuda.to_device(values_np)

        # 可変長のリストをデバイスメモリに確保
        d_indices = cuda.to_device([[] for _ in range(features_np.shape[0])])
        d_values = cuda.to_device([[] for _ in range(features_np.shape[0])])

        process_row_gpu[blocks_per_grid, threads_per_block](d_features, d_indices, d_values)

        indices_np = d_indices.copy_to_host()
        values_np = d_values.copy_to_host()

        print(indices_np[0])    
        print(values_np[0])

        # デバイスメモリからホストメモリに結果をコピー
        # indices_np = [d_indices.copy_to_host()[i] for i in range(features_np.shape[0])]
        # values_np = [d_values.copy_to_host()[i] for i in range(features_np.shape[0])]

    return indices_np, values_np


# "features"をcoordinatesに変換する関数
def to_coordinates(features):
    # print("features: {}".format(features.__sizeof__()))
    indices = [] # 非ゼロ要素のインデックス
    values = [] # 非ゼロ要素の値

    for row in features:
        row_indices = []
        row_values = []
        for i, feature in enumerate(row):
            if feature != 0.0:
                row_indices.append(i)
                row_values.append(feature)
        indices.append(row_indices)
        values.append(torch.stack(row_values))
    
    # サイズを出力
    # print("indices: {}".format(indices.__sizeof__()))
    # print("values: {}".format(values.__sizeof__()))
        
    print(indices[0])
    print(values[0])
    print(indices[1])
    print(values[1])
    
    return indices, values


# coordinatesを"features"に変換する関数
def to_features(coordinates):
    features = torch.zeros(coordinates["shape"], device="cuda")
    row = 0
    value_index = 0
    # for row_indices, row_values in zip(coordinates["coo_indices"], coordinates["values"]):
    #     for index, value in zip(row_indices, row_values):
    #         features[row, index] = torch.tensor(value)
    #     row += 1
    for row_indices in coordinates["coo_indices"]:
        for index in row_indices:
            features[row, index] = torch.tensor(coordinates["values"][value_index])
            value_index += 1
        row += 1
    return features

class VoxelRCNN_SC_Edge(Detector3DTemplate):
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
            if element != "batch_size":
                print(element)
                print(batch_dict[element])
                # print(batch_dict[element].size())

        for key in new_batch_dict.keys():
            print(key)        

        attributes = [
            "features",
            "indices",
            "spatial_shape",
            "batch_size",
            "grid",
            "voxel_num",
            "indice_dict",
            "benchmark",
            "benchmark_record",
            "thrust_allocator",
            "_timer",
            "force_algo",
            "int8_scale"
        ]
        # for  in new_batch_dict["x_conv1"]:
        # for attr in attributes:
        #     value = getattr(new_batch_dict["x_conv1"], attr, None)  # 属性が存在しない場合はNoneを返す
        #     print(f"\n{attr.capitalize()}:")
        #     print(value)
        print("features:")
        print(new_batch_dict["x_conv2"].features.size())
        features = new_batch_dict["x_conv2"].features.cpu().numpy().tolist()
        # print(features.shape())
        print(features[0])
        print(type(features[0][0]))
        print(np.array(features[0][0]).dtype)

        print("indices:")
        print(new_batch_dict["x_conv2"].indices.size())
        indices = new_batch_dict["x_conv2"].indices.cpu().numpy().tolist()
        # print(indices.shape())
        print(indices[0])
        print(type(indices[0][0]))
        print(np.array(indices[0][0]).dtype)

        print("spatial_shape:")
        spatial_shape = new_batch_dict["x_conv2"].spatial_shape
        print(spatial_shape)
        print(type(spatial_shape))
        print(type(spatial_shape[0]))
        print(spatial_shape[0].bit_length())
        print(np.array(spatial_shape).dtype)

        print("batch_size:")
        batch_size = new_batch_dict["x_conv2"].batch_size
        print(batch_size)
        print(type(batch_size))
        print(batch_size.bit_length())
        print(np.array(batch_size).dtype)

        data_pkl = pickle.dumps(new_batch_dict)
        print("data_pkl: {}".format(data_pkl.__sizeof__()))
        pkl_size = data_pkl.__sizeof__()
        
        json_dict = {}
        # for key in new_batch_dict.keys():
        #     if "x_conv" in key:
        #         json_dict[key] = {"features": new_batch_dict[key].features.tolist(), "indices": new_batch_dict[key].indices.tolist(), "spatial_shape": new_batch_dict[key].spatial_shape, "batch_size": new_batch_dict[key].batch_size}
        #     else:
        #         json_dict[key] = new_batch_dict[key]
        # data_json = json.dumps(json_dict)
        data_json = json.dumps(new_batch_dict, cls=SparseConvTensorEncoder_JSON)
        print("data_json: {}".format(data_json.__sizeof__()))
        json_size = data_json.__sizeof__()

        data_msgpack = msgpack.packb(new_batch_dict, default=SparseConvTensorEncoder_Msgpack.default, use_bin_type=True)
        print("data_msgpack: {}".format(data_msgpack.__sizeof__()))
        msgpack_size = data_msgpack.__sizeof__()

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
            new_features_numpy = {"indices_flag": indexFlags_result, #[lst.cpu().numpy().tolist() for lst in coo_indices],
                                  "values": nonzero_values, #[lst.cpu().numpy().tolist() for lst in values],
                                  "spatial_shape": new_batch_dict[element].spatial_shape, 
                                  "batch_size": new_batch_dict[element].batch_size, 
                                  "shape": new_batch_dict[element].features.shape, 
                                  "indices": new_batch_dict[element].indices.cpu().numpy().tolist()}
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

        # pickle
        pkl_start_time = time.perf_counter()
        data_pkl = pickle.dumps(send_batch_dict)
        # data_pkl = pickle.dumps(new_batch_dict)
        pkl_end_time = time.perf_counter()
        print("data_pkl: {}".format(data_pkl.__sizeof__()))
        coo_pkl_size = data_pkl.__sizeof__()
        print("pkl_time: {} [sec]".format(pkl_end_time - pkl_start_time))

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
    

class VoxelRCNN_SC_Server(Detector3DTemplate):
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
        coo_batch_dict = pickle.loads(received_data) # 送信時間計測時はコメントアウト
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
                new_features = rebuild_array(coo_batch_dict[key]["values"], coo_batch_dict[key]["indices"], coo_batch_dict[key]["shape"])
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
