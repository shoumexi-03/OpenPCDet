from .pointnet2_backbone import PointNet2Backbone, PointNet2MSG
from .spconv_backbone import VoxelBackBone8x, VoxelResBackBone8x
from .spconv_backbone_2d import PillarBackBone8x, PillarRes18BackBone8x
from .spconv_backbone_focal import VoxelBackBone8xFocal
from .spconv_backbone_voxelnext import VoxelResBackBone8xVoxelNeXt
from .spconv_backbone_voxelnext2d import VoxelResBackBone8xVoxelNeXt2D
from .spconv_unet import UNetV2
from .dsvt import DSVT

from .spconv_backbone_SC import VoxelBackBone8x_Edge
from .spconv_backbone_SC import VoxelBackBone8x_Server
from .spconv_backbone_split_1_2 import VoxelBackBone8x_Upto1, VoxelBackBone8x_From2
from .spconv_backbone_split_2_3 import VoxelBackBone8x_Upto2, VoxelBackBone8x_From3
from .spconv_backbone_split_3_4 import VoxelBackBone8x_Upto3, VoxelBackBone8x_From4
from .spconv_backbone_multi_first import VoxelBackBone8x_Upto1_Multi
from .spconv_backbone_multi_output_downsampling import VoxelBackBone8x_Upto1_Multi_Downsampling, VoxelBackBone8x_From2_Downsampling

from .spconv_backbone_multi_split_2_3 import VoxelBackBone8x_Upto2_Multi
from .spconv_backbone_multi_split_3_4 import VoxelBackBone8x_Upto3_Multi

__all__ = {
    'VoxelBackBone8x': VoxelBackBone8x,
    'UNetV2': UNetV2,
    'PointNet2Backbone': PointNet2Backbone,
    'PointNet2MSG': PointNet2MSG,
    'VoxelResBackBone8x': VoxelResBackBone8x,
    'VoxelBackBone8xFocal': VoxelBackBone8xFocal,
    'VoxelResBackBone8xVoxelNeXt': VoxelResBackBone8xVoxelNeXt,
    'VoxelResBackBone8xVoxelNeXt2D': VoxelResBackBone8xVoxelNeXt2D,
    'PillarBackBone8x': PillarBackBone8x,
    'PillarRes18BackBone8x': PillarRes18BackBone8x,
    'DSVT': DSVT,
    'VoxelBackBone8x_Edge': VoxelBackBone8x_Edge,
    'VoxelBackBone8x_Server': VoxelBackBone8x_Server,
    'VoxelBackBone8x_Upto1': VoxelBackBone8x_Upto1,
    'VoxelBackBone8x_From2': VoxelBackBone8x_From2,
    'VoxelBackBone8x_Upto2': VoxelBackBone8x_Upto2,
    'VoxelBackBone8x_From3': VoxelBackBone8x_From3,
    'VoxelBackBone8x_Upto3': VoxelBackBone8x_Upto3,
    'VoxelBackBone8x_From4': VoxelBackBone8x_From4,
    'VoxelBackBone8x_Upto1_Multi': VoxelBackBone8x_Upto1_Multi,
    'VoxelBackBone8x_Upto2_Multi': VoxelBackBone8x_Upto2_Multi,
    'VoxelBackBone8x_Upto3_Multi': VoxelBackBone8x_Upto3_Multi,
    'VoxelBackBone8x_Upto1_Multi_Downsampling': VoxelBackBone8x_Upto1_Multi_Downsampling,
    'VoxelBackBone8x_From2_Downsampling': VoxelBackBone8x_From2_Downsampling,
}
