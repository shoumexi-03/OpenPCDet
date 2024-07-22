from .detector3d_template import Detector3DTemplate
import time
import pickle


class VoxelRCNN_SERVER(Detector3DTemplate):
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

            # 処理したデータをクライアントに送信

            data_pkl = pickle.dumps(pred_dicts)
            print(data_pkl.__sizeof__())

            total_chunks = (len(data_pkl) + chunk_size - 1)
            num_chunk = int(total_chunks / chunk_size) + 1
            for chunk_index in range(num_chunk):
                start = chunk_index * chunk_size
                end = (chunk_index + 1) * chunk_size
                chunk_data = data_pkl[start:end]
                client_socket.send(chunk_data)
            client_socket.send(b"END_OF_DATA")

            aiueo = client_socket.recv(chunk_size)

            data_pkl = pickle.dumps(recall_dicts)
            # print(data_pkl.__sizeof__())

            total_chunks = (len(data_pkl) + chunk_size - 1)
            num_chunk = int(total_chunks / chunk_size) + 1
            for chunk_index in range(num_chunk):
                start = chunk_index * chunk_size
                end = (chunk_index + 1) * chunk_size
                chunk_data = data_pkl[start:end]
                client_socket.send(chunk_data)
            client_socket.send(b"END_OF_DATA")

            data_size = received_data.__sizeof__()

            return pred_dicts, recall_dicts, data_size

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
