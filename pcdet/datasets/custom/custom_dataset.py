import copy
import pickle
import os

import numpy as np
from skimage import io

from . import custom_utils
from ...ops.roiaware_pool3d import roiaware_pool3d_utils
from ...utils import box_utils, common_utils, object3d_custom
from ..dataset import DatasetTemplate

try:
    import tools.visual_utils.open3d_vis_utils as V
except Exception:
    V = None

# グローバル設定: points_2 に座標変換を適用するかどうかを制御
# True にすると読み込み時に transform_matrix が見つかれば points_2 に変換を適用します。
APPLY_POINTS2_TRANSFORM = False
# 新しいフラグ: points_2 を points_1 に統合するかどうかを制御します。
# True にすると points_1 と points_2 を結合して input_dict['points_1'] に格納し、
# points_2 にはダミー点を入れます。False の場合は個別に保持します。
MERGE_POINTS2_INTO_POINTS1 = False

class CustomDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None, ext='.bin'):
        """
        Args:
            root_path:
            dataset_cfg:
            class_names:
            training:
            logger:
        """
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger
        )
        self.split = self.dataset_cfg.DATA_SPLIT[self.mode]
        self.root_split_path = os.path.join(self.root_path, ('training' if self.split != 'test' else 'testing'))

        split_dir = os.path.join(self.root_path, 'ImageSets',(self.split + '.txt'))
        self.sample_id_list = [x.strip() for x in open(split_dir).readlines()] if os.path.exists(split_dir) else None

        self.custom_infos = []
        self.include_custom_data(self.mode)
        self.map_class_to_kitti = self.dataset_cfg.MAP_CLASS_TO_KITTI
        self.ext = ext


    def include_custom_data(self, mode):
        if self.logger is not None:
            self.logger.info('Loading Custom dataset.')
        custom_infos = []
        print(mode)

        for info_path in self.dataset_cfg.INFO_PATH[mode]:
            info_path = self.root_path / info_path
            if not info_path.exists():
                continue
            print('Loading custom info from %s' % info_path)
            with open(info_path, 'rb') as f:
                infos = pickle.load(f)
                custom_infos.extend(infos)
        
        self.custom_infos.extend(custom_infos)
        # print(custom_infos[0])

        if self.logger is not None:
            self.logger.info('Total samples for CUSTOM dataset: %d' % (len(custom_infos)))
    

    def get_infos(self, num_workers=16, has_label=True, count_inside_pts=True, sample_id_list=None):
        import concurrent.futures as futures

        # Process single scene
        def process_single_scene(sample_idx):
            print('%s sample_idx: %s' % (self.split, sample_idx))
            # define an empty dict
            info = {}
            # pts infos: dimention and idx
            pc_info = {'num_features': 4, 'lidar_idx': sample_idx}
            # add to pts infos
            info['point_cloud'] = pc_info

            # no images, calibs are need to transform the labels

            # type_to_id = {'Car': 1, 'Pedestrian': 2, 'Cyclist': 3}
            # type_to_id = {'Car': 1}
            if has_label:
                # read labels to build object list according to idx
                obj_list = self.get_label(sample_idx)
                # build an empty annotations dict
                annotations = {}
                # add to annotations ==> refer to 'object3d_custom' (no truncated,occluded,alpha,bbox)
                annotations['name'] = np.array([obj.cls_type for obj in obj_list]) # 1-dimension
                annotations['bbox'] = np.array([obj.box2d.reshape(1,4) for obj in obj_list]) # 2-dimension
                # hwl(camera) format 2-dimension: The kitti-labels are in camera-coord
                # h,w,l -> 0.21,0.22,0.33 (see object3d_custom.py h=label[8], w=label[9], l=label[10])
                #annotations['dimensions'] = np.array([[obj.l, obj.h, obj.w] for obj in obj_list])             
                annotations['dimensions'] = np.array([[obj.w, obj.h, obj.l] for obj in obj_list])
                annotations['location'] = np.concatenate([obj.loc.reshape(1,3) for obj in obj_list])
                annotations['rotation_y'] = np.array([obj.ry for obj in obj_list]) # 1-dimension

                num_objects = len([obj.cls_type for obj in obj_list if obj.cls_type != 'DontCare'])
                num_gt = len(annotations['name'])
                index = list(range(num_objects)) + [-1] * (num_gt - num_objects)
                annotations['index'] = np.array(index, dtype=np.int32)

                loc = annotations['location'][:num_objects]
                dims = annotations['dimensions'][:num_objects]
                rots = annotations['rotation_y'][:num_objects]
                
                #kitti
                #loc_lidar = calib.rect_to_lidar(loc)
                #loc_lidar = self.get_calib(loc)
                #l, h, w = dims[:, 0:1], dims[:, 1:2], dims[:, 2:3]
                #loc_lidar[:, 2] += h[:, 0] / 2
                #gt_boxes_lidar = np.concatenate([loc_lidar, l, w, h, -(np.pi / 2 + rots[..., np.newaxis])], axis=1)
                
                
                # camera -> lidar: The points of custom_dataset are already in lidar-coord
                # But the labels are in camera-coord and need to transform
                #



                loc_lidar = loc
                
                w, h, l = dims[:, 0:1], dims[:, 1:2], dims[:, 2:3]
                



                #loc_lidar[:, 2] += h[:, 0] / 2
                #print(l)
                #print(h)
                #print(w)
                # bottom center -> object center: no need for loc_lidar[:, 2] += h[:, 0] / 2
                # print("sample_idx: ", sample_idx, "loc: ", loc, "loc_lidar: " , sample_idx, loc_lidar)
                # get gt_boxes_lidar see https://zhuanlan.zhihu.com/p/152120636
                #gt_boxes_lidar = np.concatenate([loc_lidar, l, w, h, (np.pi / 2 - rots[..., np.newaxis])], axis=1) # 2-dimension array
                #gt_boxes_lidar = np.concatenate([loc,h,l,w,rots[..., np.newaxis]], axis=1)
                
                
                gt_boxes_lidar = np.concatenate([loc_lidar, l, w, h, (np.pi / 2 - rots[..., np.newaxis])], axis=1)
                #print(gt_boxes_lidar)
                annotations['gt_boxes_lidar'] = gt_boxes_lidar
                
                # add annotation info
                info['annos'] = annotations
            
            return info
        
        sample_id_list = sample_id_list if sample_id_list is not None else self.sample_id_list
        # create a thread pool to improve the velocity
        with futures.ThreadPoolExecutor(num_workers) as executor:
            infos = executor.map(process_single_scene, sample_id_list)
        # infos is a list that each element represents per frame
        return list(infos)
                

    def get_calib(self, loc):
        """
        This calibration is different from the kitti dataset.
        The transform formual of labelCloud: ROOT/labelCloud/io/labels/kitti.py: import labels
            if self.transformed:
                centroid = centroid[2], -centroid[0], centroid[1] - 2.3
            dimensions = [float(v) for v in line_elements[8:11]]
            if self.transformed:
                dimensions = dimensions[2], dimensions[1], dimensions[0]
            bbox = BBox(*centroid, *dimensions)
        """
        loc_lidar = np.concatenate([np.array((float(loc_obj[2]), float(-loc_obj[0]), float(loc_obj[1]-2.3)), dtype=np.float32).reshape(1,3) for loc_obj in loc])
        #loc_lidar = np.concatenate([np.array((float(loc_obj[0]), float(loc_obj[1]), float(loc_obj[2])), dtype=np.float32).reshape(1, 3) for loc_obj in loc])
        return loc_lidar
                

    def get_label(self, idx):
        # get labels
        label_file = self.root_split_path / 'label' / ('%s.txt' % idx)
        assert label_file.exists()
        return object3d_custom.get_objects_from_label(label_file)

    # def get_lidar(self, idx, getitem):
    #     """
    #         Loads point clouds for a sample
    #             Args:
    #                 index (int): Index of the point cloud file to get.
    #             Returns:
    #                 np.array(N, 4): point cloud.
    #     """
    #     # get lidar statistics
    #     if getitem == True:
    #         lidar_file = self.root_split_path + '/velodyne/' + ('%s.bin' % idx)
    #     else:
    #         lidar_file = self.root_split_path / 'velodyne' / ('%s.bin' % idx)
    #     return np.fromfile(str(lidar_file), dtype=np.float32).reshape(-1, 4)

    # 入力点群のディレクトリ指定に対応
    def get_lidar(self, idx, getitem, subdir):
        """
            Loads point clouds for a sample from a specified subdirectory.
                Args:
                    idx (int or str): File index (e.g., "000001").
                    subdir (str): Subdirectory, either "-1" or "-2".
                
                Returns:
                    np.array(N, 4): Point cloud with shape (N, 4).
        """
        # サブディレクトリの指定を反映
        if getitem == True:
            lidar_file = self.root_split_path + '/velodyne/' + subdir + ('/%s.bin' % idx)
        else:
            lidar_file = self.root_split_path / 'velodyne' / subdir / ('%s.bin' % idx)
        
        # ファイルを読み込んで形状を変換
        return np.fromfile(str(lidar_file), dtype=np.float32).reshape(-1, 4)


    def set_split(self, split):
        super().__init__(
            dataset_cfg=self.dataset_cfg, class_names=self.class_names, training=self.training, root_path=self.root_path, logger=self.logger
        )
        self.split = split
        self.root_split_path = self.root_path / ('training' if self.split != 'test' else 'testing')

        split_dir = self.root_path / 'ImageSets' / (self.split + '.txt')
        self.sample_id_list = [x.strip() for x in open(split_dir).readlines()] if split_dir.exists() else None


    # Create gt database for data augmentation
    def create_groundtruth_database(self, info_path=None, used_classes=None, split='train'):
        import torch

        # Specify the direction
        database_save_path_1 = Path(self.root_path) / ('gt_database_1' if split == 'train' else ('gt_database_1_%s' % split))
        database_save_path_2 = Path(self.root_path) / ('gt_database_2' if split == 'train' else ('gt_database_2_%s' % split))
        db_info_save_path = Path(self.root_path) / ('custom_dbinfos_%s.pkl' % split)

        database_save_path_1.mkdir(parents=True, exist_ok=True)
        database_save_path_2.mkdir(parents=True, exist_ok=True)
        all_db_infos = {}

        # Open 'custom_train_info.pkl'
        with open(info_path, 'rb') as f:
            infos = pickle.load(f)

        # Define the transformation matrix for points_2 -> box coordinates
        transform_matrix = np.array([
            [-7.76033938e-01,  6.30395445e-01,  1.62980686e-02,  3.70604252e+01],
            [-6.28552900e-01, -7.75314141e-01,  6.10074928e-02,  7.68650390e+00],
            [ 5.11275041e-02,  3.71212911e-02,  9.97927931e-01, -6.12326037e-01],
            [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
        ])

        # For each .bin file
        for k in range(len(infos)):
            print('gt_database sample: %d/%d' % (k + 1, len(infos)))

            # Get current scene info
            info = infos[k]
            sample_idx = info['point_cloud']['lidar_idx']
            points_1 = self.get_lidar(sample_idx, False, subdir='-1')
            points_2 = self.get_lidar(sample_idx, False, subdir='-2')

            #　値の型を確認
            print("points_1 type: ", points_1.dtype)
            print("points_2 type: ", points_2.dtype)

            # Transform points_2 to the box coordinate system
            if points_2.shape[1] > 3:
                points_2_features = points_2[:, 3:].astype(np.float32) # Extract features
            else:
                points_2_features = None
            points_2_hom = np.hstack((points_2[:, :3], np.ones((points_2.shape[0], 1))))  # Convert to homogeneous coordinates
            points_2_transformed = (transform_matrix @ points_2_hom.T).T[:, :3].astype(np.float32)  # Apply transformation
            if points_2_features is not None:
                points_2_transformed = np.hstack((points_2_transformed, points_2_features))  # Concatenate features
            print("points_2_transformed type: ", points_2_transformed.dtype)

            annos = info['annos']
            names = annos['name']
            bbox = annos['bbox']
            gt_boxes = annos['gt_boxes_lidar']
            #gt_boxes = np.array([[17.1300, 10.6600 ,-2.3000,  5.0000,   2.0000,   2.0000,  -2.6200]])

            num_obj = gt_boxes.shape[0]
            # print("points0:3 : ",points[:, 0:3])
            # print("points0:3 shape: ",points[:, 0:3].shape)
            # print("torch.from_numpy(points[:, 0:3])",torch.from_numpy(points[:, 0:3]))
            # print("torch.from_numpy(points[:, 0:3]) shape",torch.from_numpy(points[:, 0:3]).shape)
            # print("torch.from_numpy(gt_boxes)",torch.from_numpy(gt_boxes).float())
            # print("torch.from_numpy(gt_boxes) shape",torch.from_numpy(gt_boxes).shape)
            # point_indices = roiaware_pool3d_utils.points_in_boxes_cpu(
            #     torch.from_numpy(points[:, 0:3]), torch.from_numpy(gt_boxes)
            # ).numpy()  # (nboxes, npoints)
            # if np.any(point_indices != 0):
            #     print("There is at least one non-zero value.")
            for i in range(num_obj):
                # print('point_indices : ' , (point_indices[i]))
                # print('point_indices shape: ' , (point_indices[i].shape))
                print('gt_boxes : ' , (gt_boxes[i]))
                print('gt_boxes shape: ' , (gt_boxes[i].shape))
                filename_1 = '%s_%s_%d_1.bin' % (sample_idx, names[i], i)
                filename_2 = '%s_%s_%d_2.bin' % (sample_idx, names[i], i)
                filepath_1 = database_save_path_1 / filename_1
                filepath_2 = database_save_path_2 / filename_2

                # Extract points inside the GT box for both point clouds
                point_indices_1 = roiaware_pool3d_utils.points_in_boxes_cpu(
                    torch.from_numpy(points_1[:, :3]), torch.from_numpy(gt_boxes[i:i+1])  # 1つのボックスのみ渡す
                ).numpy()

                point_indices_2 = roiaware_pool3d_utils.points_in_boxes_cpu(
                    torch.from_numpy(points_2_transformed[:, :3]), torch.from_numpy(gt_boxes[i:i+1])  # 1つのボックスのみ渡す
                ).numpy()

                # Get GT points
                gt_points_1 = points_1[point_indices_1[0] > 0]
                gt_points_2 = points_2_transformed[point_indices_2[0] > 0]

                # Normalize GT points by subtracting box center
                gt_points_1[:, :3] -= gt_boxes[i, :3]
                gt_points_2[:, :3] -= gt_boxes[i, :3]
                
                # Save GT points if they exist
                if gt_points_1.shape[0] > 0:
                    with open(filepath_1, 'w') as f:
                        gt_points_1.tofile(f)

                if gt_points_2.shape[0] > 0:
                    with open(filepath_2, 'w') as f:
                        gt_points_2.tofile(f)

                if (used_classes is None) or names[i] in used_classes:
                    db_path_1 = str(filepath_1.relative_to(self.root_path))
                    db_info_1 = {
                        'name': names[i], 'path': db_path_1, 'gt_idx': i,
                        'box3d_lidar': gt_boxes[i], 'num_points_in_gt': gt_points_1.shape[0]
                    }

                    db_path_2 = str(filepath_2.relative_to(self.root_path))
                    db_info_2 = {
                        'name': names[i], 'path': db_path_2, 'gt_idx': i,
                        'box3d_lidar': gt_boxes[i], 'num_points_in_gt': gt_points_2.shape[0]
                    }

                    if names[i] in all_db_infos:
                        all_db_infos[names[i]].append(db_info_1)
                        all_db_infos[names[i]].append(db_info_2)
                    else:
                        all_db_infos[names[i]] = [db_info_1, db_info_2]

        # Output the num of all classes in database
        for k, v in all_db_infos.items():
            print('Database %s: %d' % (k, len(v)))

        with open(db_info_save_path, 'wb') as f:
            pickle.dump(all_db_infos, f)

    @staticmethod
    def generate_prediction_dicts(batch_dict, pred_dicts, class_names, output_path=None):
        """
        Args:
            batch_dict:
                frame_id:
            pred_dicts: list of pred_dicts
                pred_boxes: (N,7), Tensor
                pred_scores: (N), Tensor
                pred_lables: (N), Tensor
            class_names:
            output_path:
        Returns:
        """
        # # --- 追加: 実行時診断用デバッグ出力 ---
        # try:
        #     print(f"[DEBUG] generate_prediction_dicts: class_names (len={len(class_names)}): {class_names}")
        # except Exception:
        #     pass

        # # Try to read possible CLASS_NAMES saved in config to detect training/inference mismatch
        # try:
        #     from pcdet.config import cfg as _cfg
        #     cfg_class_names = getattr(_cfg, 'CLASS_NAMES', None)
        #     if cfg_class_names is None:
        #         model_cfg = getattr(_cfg, 'MODEL', None)
        #         if isinstance(model_cfg, dict):
        #             cfg_class_names = model_cfg.get('CLASS_NAMES', None)
        #     if cfg_class_names is not None:
        #         try:
        #             print(f"[DEBUG] Found cfg.CLASS_NAMES (len={len(cfg_class_names)}): {cfg_class_names}")
        #         except Exception:
        #             pass
        #     else:
        #         cfg_class_names = None
        # except Exception:
        #     cfg_class_names = None
        # # --- 診断出力ここまで ---

        # Cache for trained checkpoint class names and remap table
        _trained_class_names_cache = None
        _train_to_eval_idx_cache = None

        def _load_trained_class_names_from_cfg():
            """Try to find a checkpoint path in the global cfg and load CLASS_NAMES from it.
            Returns a list of class names or None.
            """
            nonlocal _trained_class_names_cache
            if _trained_class_names_cache is not None:
                return _trained_class_names_cache
            try:
                import torch
                from pcdet.config import cfg as _cfg

                # try common keys first
                candidate = None
                for key in ('WEIGHTS', 'CHECKPOINT_FILE', 'CKPT', 'MODEL_FILE', 'PRETRAINED', 'MODEL_PATH', 'MODEL_WEIGHTS'):
                    v = getattr(_cfg, key, None)
                    if isinstance(v, str) and (v.endswith('.pth') or v.endswith('.pt') or '.pth' in v or '.pt' in v):
                        candidate = v
                        break

                # scan nested dicts (MODEL/TEST/TRAIN)
                if candidate is None:
                    for attr in ('MODEL', 'TEST', 'TRAIN'):
                        sub = getattr(_cfg, attr, None)
                        if isinstance(sub, dict):
                            for kk, vv in sub.items():
                                if isinstance(vv, str) and ('.pth' in vv or '.pt' in vv):
                                    candidate = vv
                                    break
                        elif hasattr(sub, '__dict__'):
                            for kk in dir(sub):
                                if kk.startswith('_'):
                                    continue
                                try:
                                    vv = getattr(sub, kk)
                                except Exception:
                                    continue
                                if isinstance(vv, str) and ('.pth' in vv or '.pt' in vv):
                                    candidate = vv
                                    break
                        if candidate is not None:
                            break

                if candidate is None:
                    _trained_class_names_cache = None
                    return None

                ckpt = torch.load(candidate, map_location='cpu')
                # search for class names in common keys
                possible = None
                if isinstance(ckpt, dict):
                    for k in ('CLASS_NAMES', 'class_names', 'model_class_names'):
                        if k in ckpt and isinstance(ckpt[k], (list, tuple)):
                            possible = list(ckpt[k])
                            break
                    if possible is None and 'meta' in ckpt and isinstance(ckpt['meta'], dict):
                        m = ckpt['meta']
                        if 'CLASS_NAMES' in m and isinstance(m['CLASS_NAMES'], (list, tuple)):
                            possible = list(m['CLASS_NAMES'])
                    if possible is None and 'cfg' in ckpt and isinstance(ckpt['cfg'], dict):
                        cfg_from_ckpt = ckpt['cfg']
                        if 'CLASS_NAMES' in cfg_from_ckpt and isinstance(cfg_from_ckpt['CLASS_NAMES'], (list, tuple)):
                            possible = list(cfg_from_ckpt['CLASS_NAMES'])

                _trained_class_names_cache = possible
                return _trained_class_names_cache
            except Exception:
                _trained_class_names_cache = None
                return None

        def _get_train_to_eval_index_mapping():
            """Create a mapping from training class indices to evaluation class indices based on CLASS_NAMES.
            Returns a list of indices or None.
            """
            nonlocal _train_to_eval_idx_cache
            if _train_to_eval_idx_cache is not None:
                return _train_to_eval_idx_cache
            try:
                train_class_names = _load_trained_class_names_from_cfg()
                if train_class_names is None:
                    return None

                # Create a mapping from class name to index for the trained model
                name_to_train_idx = {name: idx for idx, name in enumerate(train_class_names)}

                # Create the mapping from training index to evaluation index
                mapping = []
                for name in class_names:
                    if name in name_to_train_idx:
                        mapping.append(name_to_train_idx[name])
                    else:
                        mapping.append(-1)  # Unknown class

                _train_to_eval_idx_cache = mapping
                return _train_to_eval_idx_cache
            except Exception:
                _train_to_eval_idx_cache = None
                return None

        def get_template_prediction(num_smaples):
            ret_dict = {
                'name': np.zeros(num_smaples), 'alpha' : np.zeros(num_smaples),
                'bbox': np.zeros([num_smaples, 4]),
                'dimensions': np.zeros([num_smaples, 3]), 'location': np.zeros([num_smaples, 3]),
                'rotation_y': np.zeros(num_smaples), 'score': np.zeros(num_smaples),
                'boxes_lidar': np.zeros([num_smaples, 7])
            }
            return ret_dict

        def generate_single_sample_dict(batch_index, box_dict):
            pred_scores = box_dict['pred_scores'].cpu().numpy()
            pred_boxes = box_dict['pred_boxes'].cpu().numpy()
            pred_labels = box_dict['pred_labels'].cpu().numpy()

            # allow access to outer caches
            nonlocal _trained_class_names_cache, _train_to_eval_idx_cache

            # Debug: show raw pred_labels distribution and index->name mapping for first few samples
            try:
                if batch_index < 5:
                    import numpy as _np
                    unique_vals, counts = _np.unique(pred_labels.astype(int), return_counts=True)
                    # print(f"[DEBUG] sample {batch_index} raw pred_labels unique: {dict(zip(unique_vals.tolist(), counts.tolist()))}")
                    # show mapping from index -> class name (before MAP_CLASS_TO_KITTI)
                    cls_arr_dbg = np.array(class_names)
                    mapping_preview = {int(v): cls_arr_dbg[int(v)] if 0 <= int(v) < len(cls_arr_dbg) else 'IDX_OOB' for v in unique_vals}
                    # print(f"[DEBUG] sample {batch_index} index->class mapping (pre-MAP): {mapping_preview}")
            except Exception:
                pass

            # --- 追加: pred_labels の範囲チェックと警告 ---
            try:
                if pred_labels.size > 0:
                    max_label = int(pred_labels.max())
                    min_label = int(pred_labels.min())
                    if max_label >= len(class_names) or min_label < 0:
                        # print(f"[WARNING] sample {batch_index} pred_labels range [{min_label},{max_label}] outside class_names len {len(class_names)} -> possible class-index mismatch (different ordering, 1-based vs 0-based, or trained with a different class list).")
                        pass
            except Exception:
                pass
            # --- 範囲チェックここまで ---

            # Robust mapping of numeric labels to class names:
            # pred_labels may be 0-based or 1-based. Try to normalize 1-based -> 0-based when appropriate.
            if pred_labels.size > 0:
                try:
                    pmin = int(pred_labels.min())
                    pmax = int(pred_labels.max())
                    if pmin >= 1 and pmax <= len(class_names):
                        # Most likely 1-based labels produced by model; convert to 0-based
                        try:
                            # print(f"[DEBUG] Converting pred_labels from 1-based to 0-based for sample {batch_index}")
                            pass
                        except Exception:
                            pass
                        pred_labels = (pred_labels.astype(int) - 1).astype(pred_labels.dtype)
                except Exception:
                    pass

            # If checkpoint stores CLASS_NAMES different from current class_names, remap indices
            try:
                trained_names = _load_trained_class_names_from_cfg()
                if trained_names is not None and len(trained_names) > 0:
                    # build or reuse remap table from trained-index -> eval-index
                    if _train_to_eval_idx_cache is None or _trained_class_names_cache != trained_names:
                        try:
                            train_list = list(trained_names)
                            eval_list = list(class_names)
                            remap_arr = -1 * np.ones(len(train_list), dtype=np.int32)
                            for ti, tn in enumerate(train_list):
                                if tn in eval_list:
                                    remap_arr[ti] = int(eval_list.index(tn))
                            _train_to_eval_idx_cache = remap_arr
                            _trained_class_names_cache = list(train_list)
                        except Exception:
                            _train_to_eval_idx_cache = None
                    # apply remap
                    if _train_to_eval_idx_cache is not None and pred_labels.size > 0:
                        pl = pred_labels.astype(int)
                        mapped = -1 * np.ones_like(pl)
                        mask = (pl >= 0) & (pl < _train_to_eval_idx_cache.shape[0])
                        if mask.any():
                            mapped[mask] = _train_to_eval_idx_cache[pl[mask]]
                        pred_labels = mapped
                        try:
                            # print(f"[DEBUG] Remapped pred_labels using checkpoint CLASS_NAMES -> eval CLASS_NAMES")
                            pass
                        except Exception:
                            pass
            except Exception:
                pass

            cls_arr = np.array(class_names)
            names = []
            for l in pred_labels.astype(int):
                name = 'UNK'
                if 0 <= l < len(cls_arr):
                    name = cls_arr[l]
                elif 1 <= l <= len(cls_arr):
                    name = cls_arr[l - 1]
                names.append(name)

            # Apply MAP_CLASS_TO_KITTI if available in cfg.DATA_CONFIG
            try:
                from pcdet.config import cfg as _cfg
                map_name_to_kitti = getattr(_cfg.DATA_CONFIG, 'MAP_CLASS_TO_KITTI', None)
            except Exception:
                map_name_to_kitti = None

            if map_name_to_kitti is not None:
                mapped_names = [map_name_to_kitti.get(n, n) for n in names]
            else:
                mapped_names = names

            # Initialize pred_dict template with correct number of entries
            pred_dict = get_template_prediction(pred_scores.shape[0])
            
            pred_dict['name'] = np.array(mapped_names)
            pred_dict['alpha'] = -np.arctan2(-pred_boxes[:, 1], pred_boxes[:, 0])
            pred_dict['bbox'] = np.zeros((pred_scores.shape[0], 4))  # 空の値を設定
            pred_dict['dimensions'] = pred_boxes[:, 3:6]
            pred_dict['location'] = pred_boxes[:, 0:3]
            pred_dict['rotation_y'] = pred_boxes[:, 6]
            pred_dict['score'] = pred_scores
            pred_dict['boxes_lidar'] = pred_boxes

            return pred_dict

        annos = []
        for index, box_dict in enumerate(pred_dicts):
            frame_id = batch_dict['frame_id'][index]

            single_pred_dict = generate_single_sample_dict(index, box_dict)
            single_pred_dict['frame_id'] = frame_id
            annos.append(single_pred_dict)

            # Output pred results to Output-path in .txt file 
            if output_path is not None:
                cur_det_file = output_path / ('%s.txt' % frame_id)
                with open(cur_det_file, 'w') as f:
                    bbox = single_pred_dict['bbox']
                    loc = single_pred_dict['location']
                    dims = single_pred_dict['dimensions']  # lhw -> hwl: lidar -> camera

                    for idx in range(len(bbox)):
                        print('%s -1 -1 %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f'
                            % (single_pred_dict['name'][idx], single_pred_dict['alpha'][idx],
                                bbox[idx][0], bbox[idx][1], bbox[idx][2], bbox[idx][3],
                                dims[idx][1], dims[idx][2], dims[idx][0], loc[idx][0],
                                loc[idx][1], loc[idx][2], single_pred_dict['rotation_y'][idx],
                                single_pred_dict['score'][idx]), file=f)
        # return annos をループ外に移動しました
        return annos

    def evaluation(self, det_annos, class_names, **kwargs):
        if 'annos' not in self.custom_infos[0]:
            return None, {}
        
        # from .kitti_object_eval_python import eval as kitti_eval

        # eval_det_annos = copy.deepcopy(det_annos)
        # eval_gt_annos = [copy.deepcopy(info['annos']) for info in self.custom_infos]
        # ap_result_str, ap_dict = kitti_eval.get_official_eval_result(eval_gt_annos, eval_det_annos, class_names)

        def kitti_eval(eval_det_annos, eval_gt_annos, map_name_to_kitti):
            # Try standard KITTI eval module first; if it doesn't provide the
            # expected entrypoint, fall back to the custom kitti eval inside
            # this repository.
            try:
                from ..kitti.kitti_object_eval_python import eval as kitti_eval
                # ensure expected function exists
                if not hasattr(kitti_eval, 'get_official_eval_result'):
                    raise AttributeError
            except Exception:
                from ..custom.kitti_object_eval_python import eval as kitti_eval

            # Use custom dataset utilities for KITTI-format transformation so mapping behavior is controlled here
            from . import custom_utils as custom_kitti_utils

            custom_kitti_utils.transform_annotations_to_kitti_format(eval_det_annos, map_name_to_kitti=map_name_to_kitti)
            custom_kitti_utils.transform_annotations_to_kitti_format(
                eval_gt_annos, map_name_to_kitti=map_name_to_kitti,
                info_with_fakelidar=self.dataset_cfg.get('INFO_WITH_FAKELIDAR', False)
            )
            kitti_class_names = [map_name_to_kitti[x] for x in class_names]
            ap_result_str, ap_dict = kitti_eval.get_official_eval_result(
                gt_annos=eval_gt_annos, dt_annos=eval_det_annos, current_classes=kitti_class_names, ignore_difficulty=True
            )
            return ap_result_str, ap_dict

        eval_det_annos = copy.deepcopy(det_annos)
        eval_gt_annos = [copy.deepcopy(info['annos']) for info in self.custom_infos]

        # # 長さを確認
        # print("eval_det_annos length: ", len(eval_det_annos))
        # print("eval_gt_annos length: ", len(eval_gt_annos))

        # # --- デバッグ出力を追加: マッピング前 / マッピング後のクラス名確認 ---
        # try:
        #     map_name_to_kitti_dbg = self.map_class_to_kitti
        # except Exception:
        #     map_name_to_kitti_dbg = None

        # # マッピング前のユニークなクラス名
        # orig_gt_names = set()
        # for a in eval_gt_annos:
        #     names = a.get('name', [])
        #     orig_gt_names.update([str(n) for n in names])
        # orig_dt_names = set()
        # for a in eval_det_annos:
        #     names = a.get('name', [])
        #     orig_dt_names.update([str(n) for n in names])
        # print("orig gt unique:", orig_gt_names)
        # print("orig dt unique:", orig_dt_names)

        # if map_name_to_kitti_dbg:
        #     mapped_gt = [[map_name_to_kitti_dbg.get(n, n) for n in a.get('name', [])] for a in eval_gt_annos]
        #     mapped_dt = [[map_name_to_kitti_dbg.get(n, n) for n in a.get('name', [])] for a in eval_det_annos]
        #     print("mapped gt unique:", set(sum(mapped_gt, [])))
        #     print("mapped dt unique:", set(sum(mapped_dt, [])))
        #     for i in range(min(5, len(mapped_gt))):
        #         print(f"sample {i} mapped gt:", mapped_gt[i], "dt:", mapped_dt[i])

        #     # --- 追加: クラスごとの総数を集計して表示 ---
        #     from collections import Counter
        #     gt_flat = sum(mapped_gt, [])
        #     dt_flat = sum(mapped_dt, [])
        #     gt_cnt = Counter(gt_flat)
        #     dt_cnt = Counter(dt_flat)
        #     all_classes = sorted(set(list(gt_cnt.keys()) + list(dt_cnt.keys())))
        #     print("\nClass counts summary:")
        #     for c in all_classes:
        #         print(f"  {c}: GT={gt_cnt.get(c,0)}  DT={dt_cnt.get(c,0)}")

        #     # Show top classes where DT > GT (possible overprediction)
        #     overpred = [(c, dt_cnt.get(c,0)-gt_cnt.get(c,0)) for c in all_classes]
        #     overpred = sorted(overpred, key=lambda x: x[1], reverse=True)
        #     print("\nTop over-predicted classes (DT-GT):")
        #     for c, diff in overpred[:5]:
        #         print(f"  {c}: {diff}")
        #     # --- 追加ここまで ---
        # else:
        #     print("No MAP_CLASS_TO_KITTI defined; skipping mapped-name debug.")
        # # --- デバッグ出力ここまで ---

        ap_result_str, ap_dict = kitti_eval(eval_det_annos, eval_gt_annos, self.map_class_to_kitti)

        # ユーザ要望: 評価は3D IoU のみで取得する
        # ap_dict の中から '_3d' を含むキーのみ抽出して新しい辞書を作成
        ap_dict_3d = {k: v for k, v in ap_dict.items() if '_3d' in k}

        # 簡潔な ap_result_str を再構築（クラスごとの easy/moderate/hard の 3D AP を表示）
        try:
            class_names_mapped = [self.map_class_to_kitti[x] for x in class_names]
        except Exception:
            class_names_mapped = class_names

        lines = []
        for cname in class_names_mapped:
            easy_key = f"{cname}_3d/easy_R40"
            mod_key = f"{cname}_3d/moderate_R40"
            hard_key = f"{cname}_3d/hard_R40"
            easy = ap_dict_3d.get(easy_key, 0.0)
            mod = ap_dict_3d.get(mod_key, 0.0)
            hard = ap_dict_3d.get(hard_key, 0.0)
            lines.append(f"{cname} 3D AP_R40 - easy: {easy:.4f}, moderate: {mod:.4f}, hard: {hard:.4f}")
        ap_result_str_3d = "\n".join(lines)

        # 3D 指標のみ返す
        return ap_result_str_3d, ap_dict_3d
        

    def __len__(self):
        if self._merge_all_iters_to_one_epoch:
            return len(self.sample_id_list) * self.total_epochs

        return len(self.custom_infos)


    def __getitem__(self, index):
        """
        Function:
            Read 'velodyne' folder as pointclouds
            Read 'label_2' folder as labels
            Return type 'dict'
        """
        if self._merge_all_iters_to_one_epoch:
            index = index % len(self.custom_infos)
        
        info = copy.deepcopy(self.custom_infos[index])

        sample_idx = info['point_cloud']['lidar_idx']
        get_item_list = self.dataset_cfg.get('GET_ITEM_LIST', ['points'])

        input_dict = {
            'frame_id': self.sample_id_list[index],
        }

        """
        Here infos was generated by get_infos
        """
        # print("info")
        if 'annos' in info:
            # print("info has annos")
            annos = info['annos']
            annos = common_utils.drop_info_with_name(annos, name='DontCare')
            loc, dims, rots = annos['location'], annos['dimensions'], annos['rotation_y']
            gt_names = annos['name']
            gt_boxes_lidar = annos['gt_boxes_lidar']
            
            input_dict.update({
                'gt_names': gt_names,
                'gt_boxes': gt_boxes_lidar
            })
            if "get_boxes2d" in get_item_list:
                input_dict['get_boxes2d'] = annos['bbox']
        
        # if 'points' in get_item_list:
        #     points = self.get_lidar(sample_idx, True)
        #     # import time
        #     # print(points.shape)
        #     # if points.shape[0] == 0:
        #     #     print("**********************************")
        #     #     print("sample_idx: ", sample_idx)
        #     #     time.sleep(999999)
        #     #     print("**********************************")
        #     # 000099, 000009
        #     input_dict['points'] = points
        #     input_dict.update({
        #         'gt_names': gt_names,
        #         'gt_boxes': gt_boxes_lidar
        #     })

        # 点群ペアを取得
        points_1 = self.get_lidar(sample_idx, True, subdir='-1')  # サブディレクトリ -1
        points_2 = self.get_lidar(sample_idx, True, subdir='-2')  # サブディレクトリ -2

        # print("points_1 shape: ", points_1.shape)
        # print("points_1: ", points_1)
        # print("points_2 shape: ", points_2.shape)
        # print("points_2: ", points_2)
        # # 0が含まれないpoints_2の値を５つ表示
        # print("points_2 sample values (non-zero): ", points_2[points_2[:,1]!=0][:5])

        # points_2 に座標変換を適用（グローバルフラグで制御）
        if APPLY_POINTS2_TRANSFORM:
            transform_matrix = np.array([
                [-7.76033938e-01,  6.30395445e-01,  1.62980686e-02,  3.70604252e+01],
                [-6.28552900e-01, -7.75314141e-01,  6.10074928e-02,  7.68650390e+00],
                [ 5.11275041e-02,  3.71212911e-02,  9.97927931e-01, -6.12326037e-01],
                [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
            ])

            try:
                # points_2 を box3d_lidar の座標系に変換
                # print(f"points_2 shape: {points_2.shape}")
                points_2_batch_id = points_2[:, 3]
                if points_2.shape[1] > 4:
                    points_2_features = points_2[:, 4:].astype(np.float32) # Extract features
                else:
                    points_2_features = None
                points_2_coord = points_2[:, 0:3].astype(np.float32)  # Extract XYZ coordinates
                # points_2_hom = np.hstack((points_2[:, 1:4], np.ones((points_2.shape[0], 1))))  # Convert to homogeneous coordinates
                points_2_hom = np.hstack((points_2_coord, np.ones((points_2.shape[0], 1))))  # Convert to homogeneous coordinates
                # points_2_transformed = (transform_matrix @ points_2_hom.T).T[:, :3].astype(np.float32)  # Apply transformation
                points_2_transformed = np.dot(transform_matrix, points_2_hom.T).T[:, :3].astype(np.float32)
                # points_2_transformed = points_2_transformed[:, [2, 1, 0]]  # Convert back to original axis order
                # points_2_transformed = np.hstack((points_2_batch_id[:, None], points_2_transformed))
                points_2_transformed = np.hstack((points_2_transformed, points_2_batch_id[:, None]))  # Add batch IDs back
                if points_2_features is not None:
                    points_2_transformed = np.hstack((points_2_transformed, points_2_features))  # Concatenate features
                points_2 = points_2_transformed
            except Exception:
                # 変換に失敗しても無視して読み込みを続行
                pass
        
        # print("After transform, points_2 shape: ", points_2.shape)

        # MERGE_POINTS2_INTO_POINTS1 フラグが True の場合は
        # - points_2 に座標変換を適用（上のコードブロック）し、
        # - その後 points_1 と points_2 を結合して input_dict['points_1'] に格納します。
        # False の場合は従来どおり両方を個別に格納します。
        if MERGE_POINTS2_INTO_POINTS1:
            try:
                p1 = points_1.astype(np.float32)
                p2 = points_2.astype(np.float32)
                # c1 = p1.shape[1]
                # c2 = p2.shape[1]
                # if c1 < c2:
                #     pad = np.zeros((p1.shape[0], c2 - c1), dtype=np.float32)
                #     p1 = np.hstack((p1, pad))
                # elif c2 < c1:
                #     pad = np.zeros((p2.shape[0], c1 - c2), dtype=np.float32)
                #     p2 = np.hstack((p2, pad))
                merged = np.vstack((p1, p2))
                input_dict['points_1'] = merged
                # points_2 キーは残さず以降は points_1 のみで処理

                # ダミーの1点を points_2 に入れる（列数を merged に合わせる）
                try:
                    dummy = np.zeros((1, merged.shape[1]), dtype=np.float32)
                    # id 列は 0 に設定しておく
                    dummy[0, 0] = 0.0
                    input_dict['points_2'] = dummy
                except Exception:
                    # ダミー作成に失敗したら points_2 を空にしておく
                    input_dict['points_2'] = np.zeros((0, merged.shape[1]), dtype=np.float32)

                # print("Merged points_1 shape: ", input_dict['points_1'].shape)
                # V.draw_scenes(points_1=input_dict['points_1'], points_2=input_dict['points_2'])

            except Exception:
                # 失敗時はフォールバックして従来どおり格納
                input_dict['points_1'] = points_1
                input_dict['points_2'] = points_2
        else:
            input_dict['points_1'] = points_1
            input_dict['points_2'] = points_2

        # print("input_dict['points_1'] shape: ", input_dict['points_1'].shape)
        # print("input_dict['points_2'] shape: ", input_dict['points_2'].shape)

        # 各サンプルの処理直前に出力する（DataLoader のワーカー内で出力されます）
        mode_str = 'TRAINING' if self.training else 'EVAL'
        try:
            # print(f"{mode_str}: about to process sample idx={sample_idx}, frame_id={input_dict['frame_id']}")
            pass
        except Exception:
            # print(mode_str + ": about to process sample idx=", sample_idx, "frame_id=", input_dict.get('frame_id'))
            pass

        data_dict = self.prepare_data(data_dict=input_dict)
        return data_dict


def create_custom_infos(dataset_cfg, class_names, data_path, save_path, workers=4):
    dataset = CustomDataset(dataset_cfg=dataset_cfg, class_names=class_names, root_path=data_path, training=False)
    train_split, val_split = 'train', 'val'

    # No evaluation
    train_filename = save_path / ('custom_infos_%s.pkl' % train_split)
    val_filename = save_path / ('custom_infos_%s.pkl' % val_split)
    trainval_filename = save_path / 'custom_infos_trainval.pkl'
    test_filename = save_path / 'custom_infos_test.pkl'

    print('------------------------Start to generate data infos------------------------')
    dataset.set_split(train_split)
    custom_infos_train = dataset.get_infos(num_workers=workers, has_label=True, count_inside_pts=True)
    with open(train_filename, 'wb') as f:
        pickle.dump(custom_infos_train, f)
    print('Custom info train file is save to %s' % train_filename)

    dataset.set_split(val_split)
    custom_infos_val = dataset.get_infos(num_workers=workers, has_label=True, count_inside_pts=True)
    with open(val_filename, 'wb') as f:
        pickle.dump(custom_infos_val, f)
    print('Custom info val file is saved to %s' % val_filename)

    with open(trainval_filename, 'wb') as f:
        pickle.dump(custom_infos_train + custom_infos_val, f)
    print('Custom info trainval file is saved to %s' % trainval_filename)

    dataset.set_split('test')
    custom_infos_test = dataset.get_infos(num_workers=workers, has_label=True, count_inside_pts=True)
    # custom_infos_test = dataset.get_infos(num_workers=workers, has_label=False, count_inside_pts=False)
    with open(test_filename, 'wb') as f:
        pickle.dump(custom_infos_test, f)
    print('Custom info test file is saved to %s' % test_filename)

    print('------------------------Start create groundtruth database for data augmentation------------------------')
    dataset.set_split(train_split)
    # Input the 'custom_train_info.pkl' to generate gt_database
    dataset.create_groundtruth_database(train_filename, split=train_split)
    print('------------------------Data preparation done------------------------')

if __name__=='__main__':
    import sys
    if sys.argv.__len__() > 1 and sys.argv[1] == 'create_custom_infos':
        import yaml
        from pathlib import Path
        from easydict import EasyDict
        dataset_cfg = EasyDict(yaml.safe_load(open(sys.argv[2])))
        ROOT_DIR = (Path(__file__).resolve().parent / '../../../').resolve()
        create_custom_infos(
            dataset_cfg=dataset_cfg,
            # class_names=['Car', 'Pedestrian', 'Cyclist'],
            # class_names=['Car'],
            class_names=['Car', 'Pedestrian', 'Truck'],
            data_path=ROOT_DIR / 'data' / 'custom',
            save_path=ROOT_DIR / 'data' / 'custom'
        )

