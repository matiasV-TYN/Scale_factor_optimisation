import torch
from torchvision.ops import nms

def merge_tile_predictions(detections, all_coords, tile_image_idx, conf_thres=0.001, iou_thres=0.6, device='cpu'):
    """
    Merge predictions from tiles back into original image coordinates.

    Args:
        detections: list of tensors [n,6] from NMS per tile (x1,y1,x2,y2,conf,cls) in tile-local pixels
        all_coords: list of [x0, y0, x1, y1] absolute coords of tiles in original image
        tile_image_idx: list mapping tile -> batch image index
        conf_thres: confidence threshold for filtering
        iou_thres: IoU threshold for NMS
        device: torch device

    Returns:
        dict mapping batch-image-index -> tensor [k,6] (x1,y1,x2,y2,conf,cls) in original image pixels
    """
    assert len(detections) == len(all_coords) == len(tile_image_idx)
    per_image_boxes = {}

    for tile_i, det in enumerate(detections):
        if det is None or det.nelement() == 0:
            continue

        det = det.clone().to(device)
        x0, y0, x1, y1 = all_coords[tile_i]

        #print(f"det: {det[:, :4]}")

        # shift tile-local coords to original image coords
        det[:, 0] += x0  # x1
        det[:, 1] += y0  # y1
        det[:, 2] += x0  # x2
        det[:, 3] += y0  # y2

        #print(f"det: {det[:, :4]}")

        #print(crash_here)

        per_image_boxes.setdefault(tile_image_idx[tile_i], []).append(det)

    # merge boxes per original image
    merged = {}
    for img_idx, boxes_list in per_image_boxes.items():
        all_b = torch.cat(boxes_list, dim=0)  # [M,6]
        mask = all_b[:, 4] > conf_thres
        all_b = all_b[mask]
        if all_b.size(0) == 0:
            merged[img_idx] = torch.zeros((0,6), device=device)
            continue

        final_out = []
        for c in all_b[:, 5].unique():
            c_mask = all_b[:, 5] == c
            c_boxes = all_b[c_mask][:, :4]
            c_scores = all_b[c_mask][:, 4]
            if c_boxes.numel() == 0:
                continue
            keep = nms(c_boxes, c_scores, iou_thres)
            final_out.append(all_b[c_mask][keep])

        if final_out:
            merged[img_idx] = torch.cat(final_out, dim=0)
        else:
            merged[img_idx] = torch.zeros((0,6), device=device)

    # ensure every image index in batch has an entry
    max_idx = max(tile_image_idx) if tile_image_idx else -1
    for i in range(max_idx + 1):
        if i not in merged:
            merged[i] = torch.zeros((0,6), device=device)

    return merged
