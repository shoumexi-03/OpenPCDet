from .detector3d_template import Detector3DTemplate
from .PartA2_net import PartA2Net
from .point_rcnn import PointRCNN
from .pointpillar import PointPillar
from .pv_rcnn import PVRCNN
from .second_net import SECONDNet
from .second_net_iou import SECONDNetIoU
from .caddn import CaDDN
from .voxel_rcnn import VoxelRCNN
from .centerpoint import CenterPoint
from .pv_rcnn_plusplus import PVRCNNPlusPlus
from .mppnet import MPPNet
from .mppnet_e2e import MPPNetE2E
from .pillarnet import PillarNet
from .voxelnext import VoxelNeXt
from .transfusion import TransFusion
from .bevfusion import BevFusion

from .pv_rcnn_server import PVRCNN_SERVER
from .voxel_rcnn_server import VoxelRCNN_SERVER
from .voxel_rcnn_quant import VoxelRCNN_QUANT
from .voxel_rcnn_sc import VoxelRCNN_SC_Edge
from .voxel_rcnn_sc import VoxelRCNN_SC_Server
from .voxel_rcnn_VFE import VoxelRCNN_VFE_EDGE
from .voxel_rcnn_VFE import VoxelRCNN_VFE_SERVER
from .voxel_rcnn_sc_compress import VoxelRCNN_SC_Compress_Server
from .voxel_rcnn_sc_compress import VoxelRCNN_SC_Compress_Edge
from .voxel_rcnn_multi import VoxelRCNN_Multi, VoxelRCNN_Multi_Edge, VoxelRCNN_Multi_Server
from .voxel_rcnn_multi_int8 import VoxelRCNN_Multi_Int8
from .voxel_rcnn_multi_downsampling import VoxelRCNN_Multi_Downsampling
from .voxel_rcnn_multi_autoencoder import VoxelRCNN_Multi_AutoEncoder
from .voxel_rcnn_multi_three_compression import VoxelRCNN_Multi_Three_Compression
from .voxel_rcnn_multi_encoder_quantization import VoxelRCNN_Multi_Encoder_Quantization, VoxelRCNN_Multi_Encoder_Quantization_Edge, VoxelRCNN_Multi_Encoder_Quantization_Server
from .voxel_rcnn_multi_inputs import VoxelRCNN_Multi_Inputs

__all__ = {
    'Detector3DTemplate': Detector3DTemplate,
    'SECONDNet': SECONDNet,
    'PartA2Net': PartA2Net,
    'PVRCNN': PVRCNN,
    'PVRCNN_SERVER': PVRCNN_SERVER,
    'PointPillar': PointPillar,
    'PointRCNN': PointRCNN,
    'SECONDNetIoU': SECONDNetIoU,
    'CaDDN': CaDDN,
    'VoxelRCNN': VoxelRCNN,
    'VoxelRCNN_SERVER': VoxelRCNN_SERVER,
    'VoxelRCNN_QUANT': VoxelRCNN_QUANT,
    'VoxelRCNN_SC_Edge': VoxelRCNN_SC_Edge,
    'VoxelRCNN_SC_Server': VoxelRCNN_SC_Server,
    'VoxelRCNN_VFE_Edge': VoxelRCNN_VFE_EDGE,
    'VoxelRCNN_VFE_Server': VoxelRCNN_VFE_SERVER,
    'VoxelRCNN_SC_Compress_Server': VoxelRCNN_SC_Compress_Server,
    'VoxelRCNN_SC_Compress_Edge': VoxelRCNN_SC_Compress_Edge,
    'VoxelRCNN_Multi': VoxelRCNN_Multi,
    'VoxelRCNN_Multi_Edge': VoxelRCNN_Multi_Edge,
    'VoxelRCNN_Multi_Server': VoxelRCNN_Multi_Server,
    'VoxelRCNN_Multi_Int8': VoxelRCNN_Multi_Int8,
    'VoxelRCNN_Multi_Downsampling': VoxelRCNN_Multi_Downsampling,
    'VoxelRCNN_Multi_AutoEncoder': VoxelRCNN_Multi_AutoEncoder,
    'VoxelRCNN_Multi_Three_Compression': VoxelRCNN_Multi_Three_Compression,
    'VoxelRCNN_Multi_Encoder_Quantization': VoxelRCNN_Multi_Encoder_Quantization,
    'VoxelRCNN_Multi_Encoder_Quantization_Edge': VoxelRCNN_Multi_Encoder_Quantization_Edge,
    'VoxelRCNN_Multi_Encoder_Quantization_Server': VoxelRCNN_Multi_Encoder_Quantization_Server,
    'VoxelRCNN_Multi_Inputs': VoxelRCNN_Multi_Inputs,
    'CenterPoint': CenterPoint,
    'PillarNet': PillarNet,
    'PVRCNNPlusPlus': PVRCNNPlusPlus,
    'MPPNet': MPPNet,
    'MPPNetE2E': MPPNetE2E,
    'PillarNet': PillarNet,
    'VoxelNeXt': VoxelNeXt,
    'TransFusion': TransFusion,
    'BevFusion': BevFusion,
}


def build_detector(model_cfg, num_class, dataset):
    model = __all__[model_cfg.NAME](
        model_cfg=model_cfg, num_class=num_class, dataset=dataset
    )

    return model
