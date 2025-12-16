import numpy as np
import torch

from ...utils.spconv_utils import spconv


def compress_sparseconv_tensor(sparse_tensor):
    """Per-tensor symmetric int8 quantization of a spconv SparseConvTensor.features.

    Args:
        sparse_tensor: spconv.SparseConvTensor-like object with attributes
            .features (torch.Tensor or numpy array, float32),
            .indices (torch.Tensor), .spatial_shape (sequence), .batch_size (int)

    Returns:
        dict containing compressed int8 feature bytes and metadata required for
        decompression.
    """
    # get features as numpy float32
    if isinstance(sparse_tensor.features, torch.Tensor):
        # detach in case tensor requires_grad to allow numpy() conversion
        features = sparse_tensor.features.detach().cpu().numpy().astype(np.float32)
    else:
        features = np.asarray(sparse_tensor.features, dtype=np.float32)

    # compute symmetric scale (zero_point == 0)
    max_abs = np.max(np.abs(features))
    if max_abs == 0:
        scale = 1.0
    else:
        scale = float(max_abs / 127.0)

    # quantize to int8
    q = np.round(features / scale).astype(np.int8)

    # indices -> int32 bytes
    if isinstance(sparse_tensor.indices, torch.Tensor):
        indices_np = sparse_tensor.indices.detach().cpu().numpy().astype(np.int32)
    else:
        indices_np = np.asarray(sparse_tensor.indices, dtype=np.int32)

    compressed = {
        "features_int8": q.tobytes(),
        "features_shape": features.shape,
        "scale": scale,
        "indices": indices_np.tobytes(),
        "spatial_shape": np.array(sparse_tensor.spatial_shape).astype(np.int32).tolist(),
        "batch_size": int(sparse_tensor.batch_size),
    }

    return compressed


def decompress_sparseconv_tensor(compressed_dict, device=None):
    """Decompress dict produced by `compress_sparseconv_tensor` back into a
    spconv.SparseConvTensor (features as float32 numpy array).

    Args:
        compressed_dict: dict returned from compress_sparseconv_tensor
        device: optional torch device for indices tensor (kept on cpu by default)

    Returns:
        spconv.SparseConvTensor instance with recovered float32 features.
    """
    features_shape = tuple(compressed_dict["features_shape"]) if "features_shape" in compressed_dict else None
    q = np.frombuffer(compressed_dict["features_int8"], dtype=np.int8)
    if features_shape is not None:
        q = q.reshape(features_shape)

    scale = float(compressed_dict["scale"]) if "scale" in compressed_dict else 1.0
    features = (q.astype(np.float32)) * scale

    indices = torch.tensor(np.frombuffer(compressed_dict["indices"], dtype=np.int32).reshape(-1, 4))
    if device is not None:
        indices = indices.to(device)

    spatial_shape = np.array(compressed_dict["spatial_shape"], dtype=np.int32)
    batch_size = compressed_dict["batch_size"]

    # spconv expects (features, indices, spatial_shape, batch_size)
    return spconv.SparseConvTensor(features, indices, spatial_shape, batch_size)


def compress_batch_dict(batch_dict, keys):
    """Compress any SparseConvTensor-like entries in batch_dict for given keys.
    Adds a new entry '<key>_compressed' containing the compressed dict.
    """
    for key in keys:
        if key in batch_dict:
            batch_dict[key + "_compressed"] = compress_sparseconv_tensor(batch_dict[key])
    return batch_dict


def decompress_batch_dict(batch_dict, keys, device=None):
    """Decompress entries added by compress_batch_dict and replace original keys.
    """
    for key in keys:
        comp_key = key + "_compressed"
        if comp_key in batch_dict:
            batch_dict[key] = decompress_sparseconv_tensor(batch_dict[comp_key], device=device)
    return batch_dict
