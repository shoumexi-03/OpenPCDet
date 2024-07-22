from .detector3d_template import Detector3DTemplate
import socket
import pickle
import time
import csv

# post_processingで必要となる要素
key_list_post = ["batch_size", "batch_cls_preds", "batch_box_preds", "cls_preds_normalized", "has_class_labels", "roi_labels"]


class PVRCNN_SERVER(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()

    def forward(self, client_socket):
        #for cur_module in self.module_list:
        #    batch_dict = cur_module(batch_dict)

        time_list = []

        # クライアントからデータを受信
        chunk_size = 1024 * 1024
        received_data = b""
        while True:
            data_chunk = client_socket.recv(chunk_size)
            received_data += data_chunk
            if b"END_OF_DATA" in data_chunk:
                break
        received_data = received_data.replace(b"END_OF_DATA", b"")
        #print("クライアントからデータを受信")
        #print(received_data.__sizeof__())

        #prepare_start_time = time.perf_counter()
        batch_dict = pickle.loads(received_data)
        #prepare_end_time = time.perf_counter()

        for i, cur_module in enumerate(self.module_list):
            if i < 1:
                continue
            batch_dict = cur_module(batch_dict)

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()

            ret_dict = {
                'loss': loss
            }
            return ret_dict, tb_dict, disp_dict
        else:
            pred_dicts, recall_dicts = self.post_processing(batch_dict)

            #time.sleep(0.1)

            # 処理したデータをクライアントに送信
            #pred_prepare_start_time = time.perf_counter()
            data_pkl = pickle.dumps(pred_dicts)
            #print(data_pkl.__sizeof__())
            
            total_chunks = (len(data_pkl) + chunk_size - 1)
            num_chunk = int(total_chunks / chunk_size) + 1
            #pred_prepare_end_time = time.perf_counter()
            for chunk_index in range(num_chunk):
                start = chunk_index * chunk_size
                end = (chunk_index + 1) * chunk_size
                chunk_data = data_pkl[start:end]
                client_socket.send(chunk_data)
            client_socket.send(b"END_OF_DATA")
            #pred_send_end_time = time.perf_counter()

            aiueo = client_socket.recv(chunk_size)
            
            #recall_prepare_start_time = time.perf_counter()
            data_pkl = pickle.dumps(recall_dicts)
            #print(data_pkl.__sizeof__())
            
            total_chunks = (len(data_pkl) + chunk_size - 1)
            num_chunk = int(total_chunks / chunk_size) + 1
            #recall_prepare_end_time = time.perf_counter()
            for chunk_index in range(num_chunk):
                start = chunk_index * chunk_size
                end = (chunk_index + 1) * chunk_size
                chunk_data = data_pkl[start:end]
                client_socket.send(chunk_data)
            client_socket.send(b"END_OF_DATA")
            #recall_send_end_time = time.perf_counter()

            #exit(1)

            return pred_dicts, recall_dicts #, send_elapsed_time

    def get_training_loss(self):
        disp_dict = {}
        loss_rpn, tb_dict = self.dense_head.get_loss()
        loss_point, tb_dict = self.point_head.get_loss(tb_dict)
        loss_rcnn, tb_dict = self.roi_head.get_loss(tb_dict)

        loss = loss_rpn + loss_point + loss_rcnn
        
        if hasattr(self.backbone_3d, 'get_loss'):
            loss_backbone3d, tb_dict = self.backbone_3d.get_loss(tb_dict)
            loss += loss_backbone3d
        
        return loss, tb_dict, disp_dict
