from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from face_detection_benchmark.utils import DetectionCandidate, clip_bbox


def _conv_bn(inp: int, oup: int, stride: int, leaky: float = 0.0) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True),
    )


def _conv_bn_no_relu(inp: int, oup: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
    )


def _conv_bn1x1(inp: int, oup: int, stride: int, leaky: float = 0.0) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inp, oup, 1, stride, padding=0, bias=False),
        nn.BatchNorm2d(oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True),
    )


def _conv_dw(inp: int, oup: int, stride: int, leaky: float = 0.1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
        nn.BatchNorm2d(inp),
        nn.LeakyReLU(negative_slope=leaky, inplace=True),
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm2d(oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True),
    )


class SSH(nn.Module):
    def __init__(self, in_channel: int, out_channel: int) -> None:
        super().__init__()
        assert out_channel % 4 == 0
        leaky = 0.1 if out_channel <= 64 else 0.0
        self.conv3X3 = _conv_bn_no_relu(in_channel, out_channel // 2, stride=1)
        self.conv5X5_1 = _conv_bn(in_channel, out_channel // 4, stride=1, leaky=leaky)
        self.conv5X5_2 = _conv_bn_no_relu(out_channel // 4, out_channel // 4, stride=1)
        self.conv7X7_2 = _conv_bn(out_channel // 4, out_channel // 4, stride=1, leaky=leaky)
        self.conv7x7_3 = _conv_bn_no_relu(out_channel // 4, out_channel // 4, stride=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, inputs: Tensor) -> Tensor:
        conv3x3 = self.conv3X3(inputs)
        conv5x5_intermediate = self.conv5X5_1(inputs)
        conv5x5 = self.conv5X5_2(conv5x5_intermediate)
        conv7x7 = self.conv7x7_3(self.conv7X7_2(conv5x5_intermediate))
        output = torch.cat((conv3x3, conv5x5, conv7x7), dim=1)
        return self.relu(output)


class FPN(nn.Module):
    def __init__(self, in_channels_list: list[int], out_channels: int) -> None:
        super().__init__()
        leaky = 0.1 if out_channels <= 64 else 0.0
        self.output1 = _conv_bn1x1(in_channels_list[0], out_channels, stride=1, leaky=leaky)
        self.output2 = _conv_bn1x1(in_channels_list[1], out_channels, stride=1, leaky=leaky)
        self.output3 = _conv_bn1x1(in_channels_list[2], out_channels, stride=1, leaky=leaky)
        self.merge1 = _conv_bn(out_channels, out_channels, stride=1, leaky=leaky)
        self.merge2 = _conv_bn(out_channels, out_channels, stride=1, leaky=leaky)

    def forward(self, inputs: list[Tensor]) -> list[Tensor]:
        output1 = self.output1(inputs[0])
        output2 = self.output2(inputs[1])
        output3 = self.output3(inputs[2])

        up3 = torch.nn.functional.interpolate(output3, size=output2.shape[-2:], mode="nearest")
        output2 = self.merge2(output2 + up3)

        up2 = torch.nn.functional.interpolate(output2, size=output1.shape[-2:], mode="nearest")
        output1 = self.merge1(output1 + up2)
        return [output1, output2, output3]


class MobileNetV1(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stage1 = nn.Sequential(
            _conv_bn(3, 8, 2, leaky=0.1),
            _conv_dw(8, 16, 1),
            _conv_dw(16, 32, 2),
            _conv_dw(32, 32, 1),
            _conv_dw(32, 64, 2),
            _conv_dw(64, 64, 1),
        )
        self.stage2 = nn.Sequential(
            _conv_dw(64, 128, 2),
            _conv_dw(128, 128, 1),
            _conv_dw(128, 128, 1),
            _conv_dw(128, 128, 1),
            _conv_dw(128, 128, 1),
            _conv_dw(128, 128, 1),
        )
        self.stage3 = nn.Sequential(
            _conv_dw(128, 256, 2),
            _conv_dw(256, 256, 1),
        )

    def forward(self, inputs: Tensor) -> OrderedDict[str, Tensor]:
        out1 = self.stage1(inputs)
        out2 = self.stage2(out1)
        out3 = self.stage3(out2)
        return OrderedDict(stage1=out1, stage2=out2, stage3=out3)


class ClassHead(nn.Module):
    def __init__(self, inchannels: int = 64, num_anchors: int = 2) -> None:
        super().__init__()
        self.conv1x1 = nn.Conv2d(inchannels, num_anchors * 2, kernel_size=1)

    def forward(self, inputs: Tensor) -> Tensor:
        out = self.conv1x1(inputs)
        return out.permute(0, 2, 3, 1).contiguous()


class BboxHead(nn.Module):
    def __init__(self, inchannels: int = 64, num_anchors: int = 2) -> None:
        super().__init__()
        self.conv1x1 = nn.Conv2d(inchannels, num_anchors * 4, kernel_size=1)

    def forward(self, inputs: Tensor) -> Tensor:
        out = self.conv1x1(inputs)
        return out.permute(0, 2, 3, 1).contiguous()


class LandmarkHead(nn.Module):
    def __init__(self, inchannels: int = 64, num_anchors: int = 2) -> None:
        super().__init__()
        self.conv1x1 = nn.Conv2d(inchannels, num_anchors * 10, kernel_size=1)

    def forward(self, inputs: Tensor) -> Tensor:
        out = self.conv1x1(inputs)
        return out.permute(0, 2, 3, 1).contiguous()


class RetinaFace(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = MobileNetV1()
        self.fpn = FPN(in_channels_list=[64, 128, 256], out_channels=64)
        self.ssh1 = SSH(64, 64)
        self.ssh2 = SSH(64, 64)
        self.ssh3 = SSH(64, 64)
        self.ClassHead = nn.ModuleList([ClassHead(64, 2) for _ in range(3)])
        self.BboxHead = nn.ModuleList([BboxHead(64, 2) for _ in range(3)])
        self.LandmarkHead = nn.ModuleList([LandmarkHead(64, 2) for _ in range(3)])

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        out = self.body(inputs)
        fpn = self.fpn([out["stage1"], out["stage2"], out["stage3"]])
        features = [self.ssh1(fpn[0]), self.ssh2(fpn[1]), self.ssh3(fpn[2])]

        bbox_regressions = torch.cat(
            [self.BboxHead[index](feature).view(feature.size(0), -1, 4) for index, feature in enumerate(features)],
            dim=1,
        )
        classifications = torch.cat(
            [self.ClassHead[index](feature).view(feature.size(0), -1, 2) for index, feature in enumerate(features)],
            dim=1,
        )
        landmarks = torch.cat(
            [
                self.LandmarkHead[index](feature).view(feature.size(0), -1, 10)
                for index, feature in enumerate(features)
            ],
            dim=1,
        )
        return bbox_regressions, torch.softmax(classifications, dim=-1), landmarks


class PriorBox:
    def __init__(self, image_size: tuple[int, int]) -> None:
        self.min_sizes = [[16, 32], [64, 128], [256, 512]]
        self.steps = [8, 16, 32]
        self.clip = False
        self.image_size = image_size
        self.feature_maps = [
            [int(np.ceil(image_size[0] / step)), int(np.ceil(image_size[1] / step))]
            for step in self.steps
        ]

    def forward(self) -> Tensor:
        anchors: list[float] = []
        image_height, image_width = self.image_size
        for level, feature_map in enumerate(self.feature_maps):
            min_sizes = self.min_sizes[level]
            for i in range(feature_map[0]):
                for j in range(feature_map[1]):
                    for min_size in min_sizes:
                        s_kx = min_size / image_width
                        s_ky = min_size / image_height
                        cx = (j + 0.5) * self.steps[level] / image_width
                        cy = (i + 0.5) * self.steps[level] / image_height
                        anchors.extend([cx, cy, s_kx, s_ky])
        output = torch.tensor(anchors, dtype=torch.float32).view(-1, 4)
        if self.clip:
            output.clamp_(max=1, min=0)
        return output


def decode_boxes(locations: Tensor, priors: Tensor, variances: tuple[float, float]) -> Tensor:
    boxes = torch.cat(
        (
            priors[:, :2] + locations[:, :2] * variances[0] * priors[:, 2:],
            priors[:, 2:] * torch.exp(locations[:, 2:] * variances[1]),
        ),
        dim=1,
    )
    boxes[:, :2] -= boxes[:, 2:] / 2
    boxes[:, 2:] += boxes[:, :2]
    return boxes


def decode_landmarks(locations: Tensor, priors: Tensor, variances: tuple[float, float]) -> Tensor:
    landms = torch.cat(
        (
            priors[:, :2] + locations[:, 0:2] * variances[0] * priors[:, 2:],
            priors[:, :2] + locations[:, 2:4] * variances[0] * priors[:, 2:],
            priors[:, :2] + locations[:, 4:6] * variances[0] * priors[:, 2:],
            priors[:, :2] + locations[:, 6:8] * variances[0] * priors[:, 2:],
            priors[:, :2] + locations[:, 8:10] * variances[0] * priors[:, 2:],
        ),
        dim=1,
    )
    return landms


def nms(detections: np.ndarray, threshold: float) -> list[int]:
    if detections.size == 0:
        return []
    x1 = detections[:, 0]
    y1 = detections[:, 1]
    x2 = detections[:, 2]
    y2 = detections[:, 3]
    scores = detections[:, 4]

    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        width = np.maximum(0.0, xx2 - xx1)
        height = np.maximum(0.0, yy2 - yy1)
        intersection = width * height
        union = areas[i] + areas[order[1:]] - intersection
        overlap = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        inds = np.where(overlap <= threshold)[0]
        order = order[inds + 1]
    return keep


def load_retinaface_weights(model: nn.Module, weights_path: str | Path, device: torch.device) -> None:
    checkpoint = torch.load(str(weights_path), map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    state_dict = OrderedDict()
    for key, value in checkpoint.items():
        clean_key = key.replace("module.", "")
        state_dict[clean_key] = value
    model.load_state_dict(state_dict, strict=True)


class RetinaFaceDetectorBackend:
    variance = (0.1, 0.2)

    def __init__(
        self,
        weights_path: str | Path,
        confidence_threshold: float = 0.4,
        nms_threshold: float = 0.4,
        top_k: int = 5000,
        keep_top_k: int = 750,
    ) -> None:
        self.device = torch.device("cpu")
        self.model = RetinaFace().to(self.device)
        load_retinaface_weights(self.model, weights_path, self.device)
        self.model.eval()
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self.keep_top_k = keep_top_k

    def detect(self, frame_bgr: np.ndarray, _timestamp_ms: int) -> list[DetectionCandidate]:
        image = frame_bgr.astype(np.float32)
        image_height, image_width = image.shape[:2]
        scale = torch.tensor([image_width, image_height, image_width, image_height], device=self.device)
        scale_landmarks = torch.tensor([image_width, image_height] * 5, device=self.device)

        normalized = image - np.array((104.0, 117.0, 123.0), dtype=np.float32)
        tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

        with torch.no_grad():
            locations, confidences, landmarks = self.model(tensor)
            priors = PriorBox((image_height, image_width)).forward().to(self.device)
            decoded_boxes = decode_boxes(locations.squeeze(0), priors, self.variance) * scale
            scores = confidences.squeeze(0)[:, 1]
            decoded_landmarks = decode_landmarks(landmarks.squeeze(0), priors, self.variance) * scale_landmarks

        boxes = decoded_boxes.cpu().numpy()
        scores_np = scores.cpu().numpy()
        landmarks_np = decoded_landmarks.cpu().numpy().reshape(-1, 5, 2)

        keep = np.where(scores_np > self.confidence_threshold)[0]
        if keep.size == 0:
            return []

        boxes = boxes[keep]
        scores_np = scores_np[keep]
        landmarks_np = landmarks_np[keep]

        order = scores_np.argsort()[::-1][: self.top_k]
        boxes = boxes[order]
        scores_np = scores_np[order]
        landmarks_np = landmarks_np[order]

        dets = np.hstack((boxes, scores_np[:, np.newaxis])).astype(np.float32, copy=False)
        keep_indices = nms(dets, self.nms_threshold)[: self.keep_top_k]

        candidates: list[DetectionCandidate] = []
        for idx in keep_indices:
            bbox = clip_bbox(tuple(dets[idx, :4]), frame_bgr.shape)
            landmarks_arr = landmarks_np[idx]
            candidates.append(
                DetectionCandidate(
                    bbox_xyxy=bbox,
                    confidence=float(dets[idx, 4]),
                    landmarks=np.asarray(landmarks_arr),
                )
            )
        return candidates
