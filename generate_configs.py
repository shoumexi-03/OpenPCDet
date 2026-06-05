import yaml
import copy

with open('tools/cfgs/custom_models/master_thesis/proposed/encoder_quantization/voxel_rcnn_2inputs_conv1_ae-05_float16.yaml', 'r') as f:
    base_cfg = f.read()

splits = [
    ('1_2', 'VoxelBackBone8x_Upto1_Multi', 'VoxelBackBone8x_From2', 16, [1, 1, 1], 'x_conv1'),
    ('2_3', 'VoxelBackBone8x_Upto2_Multi', 'VoxelBackBone8x_From3', 32, [2, 2, 2], 'x_conv2'),
    ('3_4', 'VoxelBackBone8x_Upto3_Multi', 'VoxelBackBone8x_From4', 64, [4, 4, 4], 'x_conv3'),
]

import os
os.makedirs('tools/cfgs/custom_models/master_thesis/proposed/ablation_split', exist_ok=True)

import re

for split_name, first, second, channels, scale, target_key in splits:
    cfg = base_cfg
    cfg = re.sub(r'BACKBONE_3D_FIRST_1:\s+NAME:\s+\w+', f'BACKBONE_3D_FIRST_1:\n        NAME: {first}', cfg)
    cfg = re.sub(r'BACKBONE_3D_FIRST_2:\s+NAME:\s+\w+', f'BACKBONE_3D_FIRST_2:\n        NAME: {first}', cfg)
    
    cfg = re.sub(r'COMPRESSION:.*?(?=    DECOMPRESSION:)', f'COMPRESSION:\n        NAME: Encoder_Quantization\n        BOTTLENECK_RATIO: 0.5\n        PRECISION: float16\n        IN_CHANNELS: {channels}\n\n', cfg, flags=re.DOTALL)
    
    cfg = re.sub(r'INTEGRATION:.*?(?=    BACKBONE_3D_SECOND:)', f'INTEGRATION:\n        NAME: Decoder_Integration_Conv\n        VOXEL_SCALE: {scale}\n        KERNEL_SIZE: 1\n        PADDING: 0\n        BOTTLENECK_RATIO: 0.5\n        IN_CHANNELS: {channels}\n        TARGET_KEY: {target_key}\n\n', cfg, flags=re.DOTALL)

    cfg = re.sub(r'BACKBONE_3D_SECOND:\s+NAME:\s+\w+', f'BACKBONE_3D_SECOND:\n        NAME: {second}', cfg)
    
    with open(f'tools/cfgs/custom_models/master_thesis/proposed/ablation_split/voxel_rcnn_2inputs_split_{split_name}.yaml', 'w') as f:
        f.write(cfg)

print("Generated.")
