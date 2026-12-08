"""Shared CLI validation and run provenance; no model is loaded on import."""
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import platform
from datetime import datetime, timezone
from dataset_utils import sha256_file


def positive_int(value):
    value=int(value)
    if value <= 0:
        raise ValueError('Must be positive')
    return value


def probability(value):
    value=float(value)
    if not 0 <= value <= 1:
        raise ValueError('Must be in [0,1]')
    return value


def provenance(args, weights=None):
    versions={}
    for name in ['ultralytics','torch','torchvision','numpy','Pillow','PyYAML']:
        try:
            versions[name]=version(name)
        except PackageNotFoundError:
            versions[name]=None
    result=dict(created_at_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                platform=platform.platform(),versions=versions,arguments=vars(args))
    if weights:
        result['checkpoint_sha256']=sha256_file(Path(weights))
    return result


def fp32_arguments(config=None):
    """Select the installed API's explicit full-precision override."""
    if config is None:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        config = DEFAULT_CFG_DICT
    if 'quantize' in config:
        # The pinned config maps legacy half=False to quantize=None.
        return {'quantize': None}
    if 'half' in config:
        return {'half': False}
    raise ValueError('Ultralytics exposes no recognized inference precision setting')


def load_checkpoint(weights, names):
    from ultralytics import YOLO
    path=Path(weights).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Trained checkpoint does not exist: {path}')
    model=YOLO(str(path))
    if model.task != 'detect' or [model.names[i] for i in range(len(model.names))] != names:
        raise ValueError('Checkpoint task/class names do not match dataset; use the fine-tuned best.pt')
    return model


def evaluation_args(parser):
    parser.add_argument('--data', required=True)
    parser.add_argument('--frozen-labels', help='Verify pre-prediction label freeze before evaluating or exporting')
    parser.add_argument('--data-root')
    parser.add_argument('--weights', required=True, help='Fine-tuned best.pt checkpoint')
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--imgsz',type=positive_int,default=640)
    parser.add_argument('--batch',type=positive_int,default=16)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--conf',type=probability,default=.001)
    parser.add_argument('--nms-iou',type=probability,default=.7)
    parser.add_argument('--max-det',type=positive_int,default=1000)
    parser.add_argument('--seed',type=int,default=42)


from contextlib import contextmanager
import logging


@contextmanager
def reject_incomplete_nms(logger=None):
    """Abort if Ultralytics NMS times out and leaves later batch images unprocessed.

    Pinned 8.4.216 emits empty result placeholders on this warning. Treating those
    as genuine zero detections would corrupt FN counts and downstream scores.
    """
    if logger is None:
        from ultralytics.utils import LOGGER
        logger=LOGGER
    class Guard(logging.Handler):
        def emit(self,record):
            message=record.getMessage()
            if 'NMS time limit' in message and 'exceeded' in message:
                raise RuntimeError('Incomplete NMS: reduce --batch and rerun in a fresh output directory. '+message)
    guard=Guard()
    logger.addHandler(guard)
    try:
        yield
    finally:
        logger.removeHandler(guard)
