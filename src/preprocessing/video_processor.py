"""Video processing and frame extraction"""
import cv2
import numpy as np
from typing import Optional, Tuple, Generator
from pathlib import Path
from src.logger import get_logger

logger = get_logger(__name__)


class VideoProcessor:
    """Handle video reading and frame extraction"""
    
    def __init__(self, video_path: str):
        self.video_path = Path(video_path)
        self.cap = cv2.VideoCapture(str(self.video_path))
        
        if not self.cap.isOpened():
            logger.error(f"Failed to open video: {self.video_path}")
            raise ValueError(f"Cannot open video: {self.video_path}")
        
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        logger.info(
            f"Video loaded: {self.video_path} | "
            f"Frames: {self.frame_count} | FPS: {self.fps} | "
            f"Resolution: {self.width}x{self.height}"
        )
    
    def read_frames(self) -> Generator[Tuple[bool, np.ndarray], None, None]:
        """Generator to read frames from video"""
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            yield ret, frame
    
    def read_frames_batch(self, batch_size: int = 32) -> Generator[np.ndarray, None, None]:
        """Read frames in batches"""
        batch = []
        for ret, frame in self.read_frames():
            if ret:
                batch.append(frame)
                if len(batch) == batch_size:
                    yield np.array(batch)
                    batch = []
        
        if batch:
            yield np.array(batch)
    
    def get_frame_at(self, frame_idx: int) -> Optional[np.ndarray]:
        """Get specific frame by index"""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        return frame if ret else None
    
    def get_total_frames(self) -> int:
        """Get total frame count"""
        return self.frame_count
    
    def get_fps(self) -> float:
        """Get frames per second"""
        return self.fps
    
    def get_duration(self) -> float:
        """Get video duration in seconds"""
        return self.frame_count / self.fps if self.fps > 0 else 0
    
    def reset(self):
        """Reset video to start"""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    def close(self):
        """Release video capture"""
        if self.cap:
            self.cap.release()
    
    def __del__(self):
        """Cleanup on destruction"""
        self.close()
