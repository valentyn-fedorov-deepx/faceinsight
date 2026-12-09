"""FaceInsight - локальна утиліта аналізу облич у відео: дзвінки, камера, записи; 3D-аватари з погляду."""
import os

__version__ = "2.0.0"

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("GLOG_minloglevel", "2")       # MediaPipe не засмічує лог попередженнями
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
