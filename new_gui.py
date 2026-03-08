import sys
from PySide2.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QLabel, QProgressBar,
    QHBoxLayout, QSpacerItem, QSizePolicy
)
from PySide2.QtCore import Qt, QTimer


class GestureGUI(QWidget):
    """
    PySide2 手勢辨識 GUI
    顯示 5 種手勢的機率條狀圖：
    - Background
    - Wave
    - Patpat
    - Cover
    - Come

    並在上方顯示目前判定的手勢名稱。
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Gesture Recognition (5-class)")
        self.resize(720, 420)

        # ========== 主 Layout ==========
        main_layout = QVBoxLayout()

        # ========== 當前手勢標籤 ==========
        self.current_gesture_label = QLabel("Current gesture: Background")
        self.current_gesture_label.setAlignment(Qt.AlignCenter)
        self.current_gesture_label.setStyleSheet(
            "font-size: 20px; font-weight: bold; padding: 10px;"
            "background-color: lightgray; border-radius: 5px;"
        )
        main_layout.addWidget(self.current_gesture_label)

        # ========== 條狀圖區域 ==========
        self.hbox = QHBoxLayout()

        # 手勢名稱（順序要對應 update_probabilities 的參數順序）
        # update_probabilities(bg, wave, patpat, cover, come, current_gesture)
        self.gesture_names = ["Background", "Wave", "Patpat", "Cover", "Come"]
        self.bars = {}  # name -> QProgressBar

        # 可調參數
        self.BAR_WIDTH = 18
        self.bar_colors = {
            "Background": "#4CAF50",  # green
            "Wave":       "#F44336",  # red
            "Patpat":       "#2196F3",  # blue
            "Cover":      "#FF9800",  # orange
            "Come":       "#9C27B0",  # purple
        }
        # 當前手勢標籤底色
        self.gesture_colors = {
            "Background": "lightgray",
            "Wave":       "#FFCDD2",
            "Patpat":       "#BBDEFB",
            "Cover":      "#FFE0B2",
            "Come":       "#E1BEE7",
        }

        # 讓整排在中間：左右各一個 Spacer
        self.hbox.addSpacerItem(QSpacerItem(40, 20, QSizePolicy.Expanding, QSizePolicy.Minimum))

        for name in self.gesture_names:
            v_layout = QVBoxLayout()

            # 直立進度條
            bar = QProgressBar()
            bar.setOrientation(Qt.Vertical)
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedWidth(self.BAR_WIDTH)

            color = self.bar_colors.get(name, "#888888")
            bar.setStyleSheet(
                "QProgressBar {"
                "    border: 1px solid #aaa;"
                "    border-radius: 3px;"
                "    background: #eeeeee;"
                "}"
                f"QProgressBar::chunk {{ background-color: {color}; }}"
            )

            v_layout.addWidget(bar, alignment=Qt.AlignBottom)

            # 手勢文字標籤
            label = QLabel(name)
            label.setAlignment(Qt.AlignCenter)
            v_layout.addWidget(label, alignment=Qt.AlignCenter)

            # 把這一條塞進水平 layout
            self.hbox.addLayout(v_layout)

            # 每個 bar 後面加一個 Spacer，讓它們平均分布
            self.hbox.addSpacerItem(QSpacerItem(20, 20, QSizePolicy.Expanding, QSizePolicy.Minimum))

            # 存進 dict
            self.bars[name] = bar

        # 右邊再補一個 Spacer
        self.hbox.addSpacerItem(QSpacerItem(40, 20, QSizePolicy.Expanding, QSizePolicy.Minimum))

        main_layout.addLayout(self.hbox)
        self.setLayout(main_layout)

    # ================= 對外介面（即時推論程式會呼叫這個） =================
    def update_probabilities(self, background_prob, wave_prob,
                             patpat_prob, cover_prob, come_prob,
                             current_gesture):
        """
        更新 5 個手勢的機率進度條 & 當前手勢標籤。

        :param background_prob: float, [0,1]
        :param wave_prob:       float, [0,1]
        :param patpat_prob:       float, [0,1]
        :param cover_prob:      float, [0,1]
        :param come_prob:       float, [0,1]
        :param current_gesture: str,  "Background"/"Wave"/"Patpat"/"Cover"/"Come"
        """
        # 避免 NaN / None
        def safe_val(p):
            try:
                if p is None:
                    return 0
                return int(max(0.0, min(1.0, float(p))) * 100)
            except Exception:
                return 0

        self.bars["Background"].setValue(safe_val(background_prob))
        self.bars["Wave"].setValue(safe_val(wave_prob))
        self.bars["Patpat"].setValue(safe_val(patpat_prob))
        self.bars["Cover"].setValue(safe_val(cover_prob))
        self.bars["Come"].setValue(safe_val(come_prob))

        # 更新上面的字
        if current_gesture not in self.gesture_colors:
            current_gesture = "Background"

        bg_color = self.gesture_colors[current_gesture]
        self.current_gesture_label.setText(f"Current gesture: {current_gesture}")
        self.current_gesture_label.setStyleSheet(
            "font-size: 20px; font-weight: bold; padding: 10px;"
            f"background-color: {bg_color}; border-radius: 5px;"
        )


# ================= 測試用主程式 =================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = GestureGUI()
    window.show()

    import random

    def simulate_data():
        # 產生 5 個隨機數，正規化成和為 1 的機率分布
        vals = [random.random() for _ in range(5)]
        s = sum(vals) or 1.0
        probs = [v / s for v in vals]
        bg, wave, patpat, cover, come = probs

        # 用最大機率的那個當 current_gesture
        gesture_list = ["Background", "Wave", "Patpat", "Cover", "Come"]
        idx = int(max(range(5), key=lambda i: probs[i]))
        gesture = gesture_list[idx]

        window.update_probabilities(bg, wave, patpat, cover, come, gesture)

    timer = QTimer()
    timer.timeout.connect(simulate_data)
    timer.start(1000)  # 每 1 秒更新一次

    sys.exit(app.exec_())
