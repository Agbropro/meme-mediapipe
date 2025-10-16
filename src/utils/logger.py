from loguru import logger
from datetime import datetime
import os
import sys
from threading import Thread
import cv2
import numpy as np

logger.remove()  # Clear any existing handlers

BASE_FORMAT = "[{time:YYYY-MM-DD HH:mm:ss}] [{level}] {message}"
logger.add(sys.stdout, format=BASE_FORMAT, level="DEBUG", backtrace=True, diagnose=True)

class Log:
    def __init__(self, to_file: bool = False):
        self.to_file = to_file
        self._init_logger()

    def _init_logger(self):
        def dynamic_format(record):
            time_str = record["time"].strftime("%Y-%m-%d %H:%M:%S")
            level = record["level"].name
            extra_fields = record["extra"]
            dynamic_tags = " ".join([f"[{v}]" for v in extra_fields.values()])
            return f"[{time_str}] [{level}] {dynamic_tags} {record['message']}\n"

        logger.remove()
        logger.add(sys.stdout, format=dynamic_format, level="DEBUG", backtrace=True, diagnose=True)

        if self.to_file:
            os.makedirs("data/log", exist_ok=True)
            log_file = f"data/log/{datetime.now().strftime('%Y-%m-%d')}.log"
            logger.add(log_file, format=dynamic_format, level="DEBUG",
                       rotation="30 MB", compression="zip", enqueue=True,
                       backtrace=True, diagnose=True)

    def get_logger(self, **extra):
        """Return a custom logger bound with extra tags. Caller decides what to log."""
        bound_logger = logger.bind(**extra)

        # Inject saving methods into the logger
        bound_logger.save_image = lambda data, key, **kwargs: self.save_file(logger_obj=bound_logger, data=data,cam_key=key, suffix="image", ext="jpg", value_key="image",**kwargs)
        bound_logger.save_crop = lambda data, key, **kwargs: self.save_file(logger_obj=bound_logger, data=data, cam_key=key, suffix="crop", ext="jpg", value_key="image",**kwargs)
        bound_logger.save_plate_crop = lambda data, key, **kwargs: self.save_file(logger_obj=bound_logger, data=data, cam_key=key, suffix="crop_plate", ext="jpg", value_key="crop_plate", **kwargs)
        bound_logger.save_npy = lambda data, key, **kwargs: self.save_file(logger_obj=bound_logger, data=data, cam_key=key, suffix="npy", ext="npy", value_key="npy", **kwargs)

        return bound_logger

    def save_file(self, logger_obj, data, cam_key, suffix, ext, value_key, **kwargs) -> str:
        # Timestamp with 3 digits after seconds
        
        parent_process = None
        if 'parent_process' in kwargs:
            parent_process = kwargs['parent_process']
    
        raw_ts = data.get("timestamp", datetime.now().strftime('%Y-%m-%d_%H-%M-%S-%f'))
        ts_dt = datetime.strptime(raw_ts, "%Y-%m-%d_%H-%M-%S-%f")
        millis = int(ts_dt.microsecond / 1000)
        ts = ts_dt.strftime('%Y-%m-%d_%H-%M-%S-') + f"{millis:03d}000"

        gate_id = data.get("gate_id", "-")
        obj_id = data.get("id", "-")

        base_dir = self._ensure_dir(f"log/{ts.split('_')[0]}")
        nested_dir = self._ensure_dir(os.path.join(base_dir, gate_id, f"{cam_key}_{suffix}"))

        if suffix == "npy":
            filename = f"{ts}_{gate_id}_{obj_id}_{cam_key}.{ext}"
        else:
            filename = f"{ts}_{gate_id}_{obj_id}_{cam_key}.{ext}"

        file_path = os.path.join(nested_dir, filename)
        file_data = data['camera'][cam_key][value_key]
        
        if parent_process != None:
            log_line = f"{parent_process} [SAVE-{suffix.upper()}] [{cam_key}] {file_path}"
        else:
            log_line = f"[SAVE-{suffix.upper()}] [{cam_key}] {file_path}"

        if ext == "npy":
            Thread(target=self._write_npy, args=(file_path, file_data), daemon=True).start()
        else:
            Thread(target=cv2.imwrite, args=(file_path, file_data), daemon=True).start()

        logger_obj.info(log_line)
        return file_path


    def _round_timestamp(self, ts_str: str) -> str:
        """Rounds microseconds to 3 decimal places."""
        try:
            dt = datetime.strptime(ts_str, "%Y-%m-%d_%H-%M-%S-%f")
        except ValueError:
            dt = datetime.now()
        return dt.strftime("%Y-%m-%d_%H-%M-%S-%f")[:-3]

    @staticmethod
    def _write_npy(path: str, array: np.ndarray):
        with open(path, 'wb') as f:
            np.save(f, array)

    @staticmethod
    def _ensure_dir(path: str) -> str:
        os.makedirs(path, exist_ok=True)
        return path
