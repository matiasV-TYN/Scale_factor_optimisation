import torch
import random
from torch.utils.data import Dataset
import torch.nn.functional as F
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches


DEBUG_SAVE = False
DEBUG_DIR = "debug_tiles"
os.makedirs(DEBUG_DIR, exist_ok=True)

class TiledDatasetWrapper(Dataset):
    """
    Wraps LoadImagesAndLabels to produce tiles on the fly.
    TRAIN: returns one random tile
    VAL:   returns full image (no nested list)
    """
    def __init__(self, dataset, tile_size=640, min_overlap=0.2, max_tiles=5, mode='train', scale_factor=1.0, hyp=None):
        self.dataset = dataset
        self.tile_size = tile_size
        self.min_overlap = min_overlap
        self.max_tiles = max_tiles
        self.mode = mode

        self.scale_factor = scale_factor
        print(f"sf: {self.scale_factor}")

        # Calculate n and a for given scale_factor
        tile_cfg = None
        if scale_factor == 1.0:
            tile_cfg = (1, 0)
        else:
            for n in range(2, self.max_tiles + 1):
                a = ((n / np.sqrt(self.scale_factor)) - 1) / (n - 1)
                #print(f"n: {n}")
                #print(f"a: {a}")
                if a >= self.min_overlap:
                    tile_cfg = (n, a)
                    break

        if tile_cfg == None:
            print("NO TILING CFG FOUND")
            quit()

        print(f"tile_cfg: {tile_cfg}")

        self.val_min_tiles = tile_cfg[0]
        self.val_max_tiles = tile_cfg[0]
        self.min_overlap = tile_cfg[1]
        self.max_overlap = tile_cfg[1]

        # expose required attributes for YOLOv3
        self.labels = getattr(dataset, 'labels', None)
        self.n = getattr(dataset, 'n', len(dataset))
        self.im_files = getattr(dataset, 'im_files', None)
        self.label_files = getattr(dataset, 'label_files', None)
        self.shapes = getattr(dataset, 'shapes', None)
        self.indices = getattr(dataset, 'indices', None)

        if hyp is not None:
            self.dataset.hyp = hyp

    def __len__(self):
        return len(self.dataset)

    def __getattr__(self, name):
        return getattr(self.dataset, name)

    def __getitem__(self, index):

        item = self.dataset[index]
        img, labels = item[0], item[1]
        extra = item[2:]  # path, shapes, etc.
        path = extra[0]

        if self.mode == 'train':
            img_t, labels_t = self.random_tile(img, labels)
            if DEBUG_SAVE:
                if hasattr(img_t, "permute"):
                    img_t_np = img_t.permute(1, 2, 0).cpu().numpy()
                else:
                    img_t_np = img_t

                # convert RGB→BGR for cv2
                img_t_np = img_t_np[:, :, ::-1]

                save_name = f"debug_tiles/{os.path.basename(path)}_train.jpg"
                #print(f"Saving: {save_name}")
                cv2.imwrite(save_name,
                            img_t_np.astype(np.uint8))
                save_name = f"debug_tiles/{os.path.basename(path)}_train_labels.jpg"
                show_tile_with_labels(img_t, labels_t, save_path=save_name)
            return img_t, labels_t, *extra
        else:
            tiles, tile_labels_list, tile_coords, source_size = self.generate_val_tiles(img, labels)
            if DEBUG_SAVE:
                if hasattr(tiles[0], "permute"):
                    img_t_np = tiles[0].permute(1, 2, 0).cpu().numpy()
                else:
                    img_t_np = tiles[0]

                # convert RGB→BGR for cv2
                img_t_np = img_t_np[:, :, ::-1]

                save_name = f"debug_tiles/{os.path.basename(path)}_val.jpg"
                #print(f"Saving: {save_name}")
                cv2.imwrite(save_name,
                            img_t_np.astype(np.uint8))
                save_name = f"debug_tiles/{os.path.basename(path)}_val_labels.jpg"
                show_tile_with_labels(tiles[0], tile_labels_list[0], save_path=save_name)

            return tiles, tile_labels_list, tile_coords, source_size, path, extra[1] if len(extra) > 1 else None, index


    def random_tile(self, img, labels):
        max_attempts = 100

        # Generate random tiling configuration. This assumes square images and same tiles per axis.
        rand_tiles_per_axis = random.randint(self.val_min_tiles, self.val_max_tiles)
        if rand_tiles_per_axis == 1:
            rand_overlap = 0
        else:
            rand_overlap = random.uniform(self.min_overlap, self.max_overlap)
        source_size = int((rand_tiles_per_axis * self.tile_size) / (rand_overlap * (rand_tiles_per_axis - 1) + 1))

        # Resize image to source size
        img = img.unsqueeze(0)
        img = F.interpolate(img, size=(source_size, source_size), mode='nearest')
        img = img.squeeze(0)

        h, w = img.shape[-2], img.shape[-1]  # supports C,H,W
        ts = self.tile_size

        assert ts < h and ts < w, "Source image too small"

        attempt = 0
        while(attempt < max_attempts):
            attempt += 1
            # Pick random location for tile
            x1 = random.randint(0, w-ts)    # Left edge
            y1 = random.randint(0, h-ts)    # Top edge
            x2 = x1 + ts                    # Right edge
            y2 = y1 + ts                    # Bottom edge

            # Adjust labels
            tile_labels = self.adjust_labels(labels, (x1, y1, x2, y2), w, h)
            if(len(tile_labels)):
                tile_img = img[:, y1:y2, x1:x2].clone() if img.ndim == 3 else img[y1:y2, x1:x2].clone()
                return tile_img, tile_labels

        # If no tile with objects found in all attempts, return central tile regardless of if it has objects
        y1 = max(0, (h - ts) // 2)
        x1 = max(0, (w - ts) // 2)
        tile_img = img[:, y1:y1+ts, x1:x1+ts].clone() if img.ndim == 3 else img[y1:y1+ts, x1:x1+ts].clone()
        tile_labels = self.adjust_labels(labels, (x1, y1, x1+ts, y1+ts), w, h)
        return tile_img, tile_labels


    def generate_val_tiles(self, img, labels):
        rand_tiles_per_axis = random.randint(self.val_min_tiles, self.val_max_tiles)
        if rand_tiles_per_axis == 1:
            rand_overlap = 0
        else:
            rand_overlap = random.uniform(self.min_overlap, self.max_overlap)
        source_size = int((rand_tiles_per_axis * self.tile_size) / (rand_overlap * (rand_tiles_per_axis - 1) + 1))

        # Resize image to source size
        img = img.unsqueeze(0)
        img = F.interpolate(img, size=(source_size, source_size), mode='nearest')
        img = img.squeeze(0)

        h, w = img.shape[-2], img.shape[-1]
        ts = self.tile_size

        stride_h = int(ts - source_size * rand_overlap)
        stride_w = int(ts - source_size * rand_overlap)
        y_positions = list(range(0, max(h - ts + 1, 1), stride_h))
        x_positions = list(range(0, max(w - ts + 1, 1), stride_w))
        assert y_positions[-1] + ts <= source_size, "Stride rounding error"
        assert x_positions[-1] + ts <= source_size, "Stride rounding error"

        tiles = []
        tile_labels_list = []
        tile_coords = []

        for y in y_positions:
            for x in x_positions:
                tile_labels = self.adjust_labels(labels, (x, y, x+ts, y+ts), w, h, full_image=True)
                #if len(tile_labels):
                tile_img = img[:, y:y+ts, x:x+ts].clone() if img.ndim == 3 else img[y:y+ts, x:x+ts].clone()
                tiles.append(tile_img)
                tile_labels_list.append(tile_labels)
                tile_coords.append((x, y, x+ts, y+ts))

        return tiles, tile_labels_list, tile_coords, source_size

    def adjust_labels(self, labels, tile_rect, img_w, img_h, area_thresh=0.3, full_image=False):
        """
        If full_image=True, returns GT boxes relative to the full image (x_min, y_min, x_max, y_max).
        Otherwise, returns GT boxes relative to the tile (0-1 normalized coordinates).
        """
        tx1, ty1, tx2, ty2 = tile_rect

        tile_labels = []
        for label in labels:
            if len(label) == 6:  # mosaic format
                _, cls, bx, by, bw, bh = label
            else:
                cls, bx, by, bw, bh = label

            bx_abs = bx * img_w
            by_abs = by * img_h
            bw_abs = bw * img_w
            bh_abs = bh * img_h
            x_min = bx_abs - bw_abs / 2
            y_min = by_abs - bh_abs / 2
            x_max = bx_abs + bw_abs / 2
            y_max = by_abs + bh_abs / 2

            # --- Original box area ---
            orig_area = max(0, x_max - x_min) * max(0, y_max - y_min)
            if orig_area <= 0:
                continue

            # --- Compute intersection with tile ---
            ix1 = max(x_min, tx1)
            iy1 = max(y_min, ty1)
            ix2 = min(x_max, tx2)
            iy2 = min(y_max, ty2)

            if ix2 <= ix1 or iy2 <= iy1:
                continue

            inter_area = (ix2 - ix1) * (iy2 - iy1)
            visible_ratio = inter_area / orig_area
            if visible_ratio < area_thresh:
                continue

            if full_image:
                # Return boxes in full image coordinates
                tile_labels.append([cls, ix1, iy1, ix2, iy2])
            else:
                # Return boxes relative to tile
                x_min_t = max(x_min - tx1, 0)
                y_min_t = max(y_min - ty1, 0)
                x_max_t = min(x_max - tx1, tx2 - tx1)
                y_max_t = min(y_max - ty1, ty2 - ty1)

                bx_t = (x_min_t + x_max_t) / 2 / (tx2 - tx1)
                by_t = (y_min_t + y_max_t) / 2 / (ty2 - ty1)
                bw_t = (x_max_t - x_min_t) / (tx2 - tx1)
                bh_t = (y_max_t - y_min_t) / (ty2 - ty1)

                tile_labels.append([cls, bx_t, by_t, bw_t, bh_t])

        if len(tile_labels):
            tile_labels = torch.tensor(tile_labels, dtype=torch.float32)
            img_idx_col = torch.zeros((tile_labels.shape[0], 1), dtype=tile_labels.dtype)
            tile_labels = torch.cat([img_idx_col, tile_labels], dim=1)  # (n,6)
            return tile_labels
        else:
            return torch.empty((0, 6), dtype=torch.float32)


def tiled_collate_fn(batch):
    """
    Collate for TiledDatasetWrapper.

    TRAIN:
      - input items: (tile_img:Tensor, labels:Tensor (n,6) with img_idx maybe 0, path, shapes, ...)
      - returns: (imgs:Tensor (B,C,H,W), targets:Tensor (N,6), paths, shapes, ...)
      - IMPORTANT: fills targets[:,0] with correct batch-local indices

    VAL:
      - input items: (tiles_list, tile_labels_list, tile_coords, path, shapes, orig_index)
      - returns: (all_tiles:Tensor (N_tiles,C,H,W), all_labels:list[tensor], all_coords:list, tile_image_idx:list[int], per_image_extras:list)
    """

    # TRAINING branch
    if isinstance(batch[0][0], torch.Tensor) and batch[0][0].ndim == 3:
        imgs, labels_list, *extras = zip(*batch)  # labels_list: tuple of tensors (n_i,6)
        imgs = torch.stack(imgs, 0)

        # Ensure labels are tensors on CPU and writable
        fixed_labels = []
        for i, l in enumerate(labels_list):
            if isinstance(l, np.ndarray):
                l = torch.from_numpy(l)
            if not isinstance(l, torch.Tensor):
                # empty or unexpected: skip/convert
                try:
                    l = torch.tensor(l, dtype=torch.float32)
                except Exception:
                    l = torch.zeros((0,6), dtype=torch.float32)
            # if empty, keep as (0,6) float tensor
            if l.numel() == 0:
                fixed_labels.append(l.to(dtype=torch.float32))
                continue
            # Overwrite image index column with correct batch index
            # Ensure shape is (n,6)
            if l.dim() == 1 and l.shape[0] == 6:
                l = l.unsqueeze(0)
            # cast to float32
            l = l.to(dtype=torch.float32)
            l[:, 0] = float(i)
            fixed_labels.append(l)

        # Concatenate safely (handle zero-length tensors)
        if len(fixed_labels):
            nonempty = [x for x in fixed_labels if x.numel() > 0]
            if len(nonempty):
                targets = torch.cat(nonempty, 0)
            else:
                targets = torch.zeros((0, 6), dtype=torch.float32)
        else:
            targets = torch.zeros((0, 6), dtype=torch.float32)

        return imgs, targets, *extras

    # VALIDATION branch

    all_tiles = []
    all_labels = []
    all_coords = []
    tile_source_size = []
    tile_image_idx = []
    per_image_extras = []

    for img_idx_in_batch, sample in enumerate(batch):
        tiles, tile_labels_list, tile_coords, source_size, path, shapes, orig_index = sample
        per_image_extras.append((path, shapes, orig_index))
        tile_source_size.append(source_size)
        #print(f"len(tiles): {len(tiles)}")

        # flatten tiles and record which batch image they belong to
        for t, lab, coord in zip(tiles, tile_labels_list, tile_coords):
            all_tiles.append(t)
            # ensure label tensors are torch tensors on cpu
            if isinstance(lab, np.ndarray):
                lab = torch.from_numpy(lab)
            all_labels.append(lab if isinstance(lab, torch.Tensor) else torch.tensor(lab, dtype=torch.float32))
            all_coords.append(coord)
            tile_image_idx.append(img_idx_in_batch)

    if len(all_tiles):
        all_tiles = torch.stack(all_tiles, 0)
    else:
        all_tiles = torch.zeros((0, 3, 1, 1), dtype=torch.float32)

    return all_tiles, all_labels, all_coords, tile_image_idx, tile_source_size, per_image_extras


def show_tile_with_labels(tile_img, labels, save_path=None):
    """
    Display a tile image with its labels as bounding boxes.
    tile_img: torch.Tensor or np.ndarray, shape (C,H,W) or (H,W,C)
    labels: torch.Tensor of shape (n,6) [img_idx, cls, cx, cy, w, h], normalized [0,1]
    """
    # Convert torch Tensor to numpy HWC format
    if isinstance(tile_img, torch.Tensor):
        tile_img = tile_img.detach().cpu().numpy()
        if tile_img.ndim == 3:
            tile_img = np.transpose(tile_img, (1, 2, 0))  # C,H,W -> H,W,C

    fig, ax = plt.subplots(1)
    ax.imshow(tile_img.astype(np.uint8) if tile_img.dtype != np.uint8 else tile_img)

    h, w = tile_img.shape[:2]

    for label in labels:
        cls, cx, cy, bw, bh = label[1:].tolist()
        # convert normalized cx,cy,w,h to xy coordinates
        x_min = (cx - bw/2) * w
        y_min = (cy - bh/2) * h
        rect_w = bw * w
        rect_h = bh * h

        rect = patches.Rectangle((x_min, y_min), rect_w, rect_h,
                                 linewidth=2, edgecolor='r', facecolor='none')
        ax.add_patch(rect)
        ax.text(x_min, y_min - 2, f"{int(cls)}", color='yellow', fontsize=10, weight='bold')

    if save_path is not None:
        plt.savefig(save_path)
