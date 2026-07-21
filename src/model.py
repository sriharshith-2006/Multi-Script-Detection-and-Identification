from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead
def get_model(num_classes):
    model = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")
    # Bangla avg box: 332x148 → fits well in 256-512 anchors
    # Latin avg box:  153x53  → fits in 64-128 anchors
    # Telugu avg box: 205x83  → fits in 128-256 anchors
    anchor_generator = AnchorGenerator(
        sizes=(
            (8,16),
            (32,64),
            (64,128),
            (128,256),
            (256,768),
        ),
        aspect_ratios=((0.25, 0.5, 1.0, 2.0, 4.0),) * 5
    )
    model.rpn.anchor_generator = anchor_generator
    num_anchors = anchor_generator.num_anchors_per_location()[0]
    in_channels = model.backbone.out_channels
    model.rpn.head = RPNHead(in_channels, num_anchors)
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