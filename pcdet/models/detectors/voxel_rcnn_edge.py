from .detector3d_template import Detector3DTemplate
import time
import pickle


class VoxelRCNN_EDGE(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()

    def forward(self, batch_dict, client_socket):
        # for cur_module in self.module_list:
        #     batch_dict = cur_module(batch_dict)

        for i, cur_module in enumerate(self.module_list):
            if i > 1:
                break
            batch_dict = cur_module(batch_dict)

        # クライアントからサーバーにデータを送信
        chunk_size = 1024 * 1024

        data_pkl = pickle.dumps(batch_dict)
        #data_pkl = pickle.dumps(new_batch_dict)
        print(data_pkl.__sizeof__())

        send_start_time = time.perf_counter() # 送信開始時刻(送信時間計測用)
        total_chunks = (len(data_pkl) + chunk_size - 1)
        num_chunk = int(total_chunks / chunk_size) + 1
        for chunk_index in range(num_chunk):
            start = chunk_index * chunk_size
            end = (chunk_index + 1) * chunk_size
            chunk_data = data_pkl[start:end]
            client_socket.send(chunk_data)
        client_socket.send(b"END_OF_DATA")
    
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
        #print(received_data.__sizeof__())
        pred_dicts = pickle.loads(received_data)

        client_socket.send(b"Finish pred_dict")

        received_data = b""
        while True:
            data_chunk = client_socket.recv(chunk_size)
            received_data += data_chunk
            if b"END_OF_DATA" in data_chunk:
                break
        received_data = received_data.replace(b"END_OF_DATA", b"")
        #print(received_data.__sizeof__())
        recall_dicts = pickle.loads(received_data)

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
