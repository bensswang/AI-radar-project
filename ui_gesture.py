# gesture_gui_pyside.py
from PySide2 import QtWidgets, QtCore
target_gesture="Run" #是需求改成Run或Walk
class GestureGUI(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Realtime Gesture - 2 classes (BG/{target_gesture})")
        self.resize(420, 220)

        # 標題
        title = QtWidgets.QLabel(f"Background / {target_gesture} Probabilities")
        title.setAlignment(QtCore.Qt.AlignCenter)
        title.setStyleSheet("font-size:18px; font-weight:600;")

        # BG
        self.bg_label = QtWidgets.QLabel("Background: 0.00")
        self.bg_bar = QtWidgets.QProgressBar()
        self.bg_bar.setRange(0, 100)

        # tar
        self.tar_label = QtWidgets.QLabel(f"{target_gesture}: 0.00")
        self.tar_bar = QtWidgets.QProgressBar()
        self.tar_bar.setRange(0, 100)

        # 當前狀態
        self.state_label = QtWidgets.QLabel("Current: Background")
        self.state_label.setAlignment(QtCore.Qt.AlignCenter)
        self.state_label.setStyleSheet("font-size:16px; padding:6px;")

        # 版面
        form = QtWidgets.QFormLayout()
        form.addRow(self.bg_label, self.bg_bar)
        form.addRow(self.tar_label, self.wave_bar)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(title)
        layout.addLayout(form)
        layout.addWidget(self.state_label)

    def update_probabilities(self, bg: float, tar: float, current: str):
        """相容舊接口，只使用 bg/tar。"""
        bg = float(bg); tar = float(tar)
        self.bg_bar.setValue(int(round(bg * 100)))
        self.tar_bar.setValue(int(round(tar * 100)))
        self.bg_label.setText(f"Background: {bg:.2f}")
        self.tar_label.setText(f"{target_gesture}: {tar:.2f}")
        self.state_label.setText(f"Current: {current}")
