from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead


def get_model(num_classes):
    model = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")

    # After resizing images to max 800px:
    # Avg image: 833x425 → resized to ~800x385
    # Bangla avg box: 332x148 → fits well in 256-512 anchors
    # Latin avg box:  153x53  → fits in 64-128 anchors
    # Telugu avg box: 205x83  → fits in 128-256 anchors
    #
    # NOTE: earlier eval (pre-sampler-fix model) showed Latin/English as the
    # worst-recalled class (76.29% loc recall) despite best classification
    # accuracy when found (99.30%). Anchor coverage check showed 13.4% of
    # Latin boxes fell below the smallest anchor's min area (MinArea=29px^2
    # vs smallest anchor area of 256px^2), and 6.1% had width/height below
    # the 8px anchor floor. That's a structural RPN miss, not a data-volume
    # problem, so we add a smaller anchor tier below.
    anchor_generator = AnchorGenerator(
        sizes=(
            (8,   16),
            (32,  64),
            (64,  128),
            (128, 256),
            (256, 768),   # new — for oversized Bangla banners
        ),
        aspect_ratios=((0.25, 0.5, 1.0, 2.0, 4.0),) * 5
    )
    model.rpn.anchor_generator = anchor_generator

    num_anchors = anchor_generator.num_anchors_per_location()[0]
    in_channels = model.backbone.out_channels
    model.rpn.head = RPNHead(in_channels, num_anchors)

    # Balanced proposals — not too many to avoid OOM
    # (extra anchor tier increases proposal volume a bit; watch first epoch
    # memory if you're tight on GPU headroom)
    model.rpn.pre_nms_top_n_train  = 3000
    model.rpn.post_nms_top_n_train = 1500
    model.rpn.pre_nms_top_n_test   = 1500
    model.rpn.post_nms_top_n_test  = 750

    model.roi_heads.score_thresh       = 0.3
    model.roi_heads.nms_thresh         = 0.3
    model.roi_heads.detections_per_img = 200

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model