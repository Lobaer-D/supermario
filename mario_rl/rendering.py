"""用已有OpenCV显示RGB画面，避开旧Pyglet在Windows/Python3.13的COM错误。"""
import time

import cv2


class FrameViewer:
    """只负责显示，不改变策略动作、奖励或学习状态；show返回False表示用户退出。"""
    def __init__(self, *, fps):
        self.title = 'Mario PPO - Esc/Q to exit'
        self.period = 1.0 / fps
        self.next_frame = time.perf_counter()
        self.created = False

    def show(self, rgb):
        if not self.created:
            cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.title, rgb.shape[1] * 3, rgb.shape[0] * 3)
            self.created = True
        elif cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
            return False
        cv2.imshow(self.title, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        # 游戏帧是RGB，OpenCV要求BGR；显示速度按决策帧率估算，不等于真实模拟器耗时。
        delay = max(1, round(1000 * (self.next_frame - time.perf_counter())))
        key = cv2.waitKey(delay) & 0xff
        self.next_frame = time.perf_counter() + self.period
        return key not in (27, ord('q'), ord('Q')) and (
            cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) >= 1)

    def close(self):
        if self.created:
            try:
                cv2.destroyWindow(self.title)
            except cv2.error:
                pass  # 用户可能已经用窗口关闭按钮销毁它。
            self.created = False
