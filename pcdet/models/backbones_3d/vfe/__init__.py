from .mean_vfe import MeanVFE
from .pillar_vfe import PillarVFE
from .dynamic_mean_vfe import DynamicMeanVFE
from .dynamic_pillar_vfe import DynamicPillarVFE, DynamicPillarVFESimple2D
from .dynamic_voxel_vfe import DynamicVoxelVFE
from .image_vfe import ImageVFE
from .vfe_template import VFETemplate

from .mean_vfe_multi import MeanVFE_Multi
from .mean_vfe_multi_inputs import MeanVFE_Multi_Inputs
from .mean_vfe_only import MeanVFE_Only

__all__ = {
    'VFETemplate': VFETemplate,
    'MeanVFE': MeanVFE,
    'MeanVFE_Multi': MeanVFE_Multi,
    'MeanVFE_Multi_Inputs': MeanVFE_Multi_Inputs,
    'MeanVFE_Only': MeanVFE_Only,
    'PillarVFE': PillarVFE,
    'ImageVFE': ImageVFE,
    'DynMeanVFE': DynamicMeanVFE,
    'DynPillarVFE': DynamicPillarVFE,
    'DynamicPillarVFESimple2D': DynamicPillarVFESimple2D,
    'DynamicVoxelVFE': DynamicVoxelVFE,
}
