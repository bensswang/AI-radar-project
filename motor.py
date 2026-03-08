import os
import sys
import time
from wsgiref.validate import header_re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import serial
from PySide2 import QtWidgets, QtCore

# 路徑與參數
MODEL_PATH   = r"C:\Users\user\Downloads\mmWave\mmWave\radar-gesture-recognition-chore-update-20250815\src\output\models\20251019_104106\1018_cover_3d_cnn_model_converted.pth"
SETTING_FILE = r"C:\\Users\\user\\Downloads\\mmWave\\mmWave\\radar-gesture-recognition-chore-update-20250815\\TempParam\\K60168-Test-00256-008-v0.0.8-20230717_60cm"
target_gesture="Run" #這裡依照測試需求，改成Run或Walk
WINDOW_SIZE      = 30
STREAM_TYPE      = "feature_map"  # 或 "raw_data"
CLASS_NAMES      = ["__background__", target_gesture]

# 狀態與門檻參數
ENTER_TH         = 0.40   # 進入 目標手勢
EXIT_TH          = 0.20   # 回到 BG
WARMUP_WINDOWS   = 3
MOTION_EPS       = 1e-3
EMA_ALPHA        = 0.10



# ---- Arduino Serial 設定 ----
ARDUINO_PORT     = "COM5"   # 改成連接到的Arduino 埠
ARDUINO_BAUD     = 9600
TRIGGER_THRESHOLD = 0.4     # target_gesture 機率 >= 特定機率 就觸發(run是25%)
RESET_THRESHOLD   = 0.2     # target_gesture 掉到低於這個值才重新允許下一次觸發

# ======== 你的 GUI 元件 ========
from ui_gesture import GestureGUI

# ======== Kaiku / KKT imports ========
from KKT_Module import kgl
from KKT_Module.DataReceive.Core import Results
from KKT_Module.DataReceive.DataReceiver import MultiResult4168BReceiver
from KKT_Module.FiniteReceiverMachine import FRM
from KKT_Module.SettingProcess.SettingConfig import SettingConfigs
from KKT_Module.SettingProcess.SettingProccess import SettingProc
from KKT_Module.GuiUpdater.GuiUpdater import Updater


# ---------- Kaiku helpers ----------
def connect_device():
    try:
        device = kgl.ksoclib.connectDevice()
        if device == 'Unknow':
            ret = QtWidgets.QMessageBox.warning(
                None, 'Unknown Device', 'Please reconnect device and try again',
                QtWidgets.QMessageBox.Ok | QtWidgets.QMessageBox.Cancel
            )
            if ret == QtWidgets.QMessageBox.Ok:
                connect_device()
    except Exception:
        ret = QtWidgets.QMessageBox.warning(
            None, 'Connection Failed', 'Please reconnect device and try again',
            QtWidgets.QMessageBox.Ok | QtWidgets.QMessageBox.Cancel
        )
        if ret == QtWidgets.QMessageBox.Ok:
            connect_device()

def run_setting_script(setting_name: str):
    ksp = SettingProc()
    cfg = SettingConfigs()
    cfg.Chip_ID = kgl.ksoclib.getChipID().split(' ')[0]
    cfg.Processes = [
        'Reset Device',
        'Gen Process Script',
        'Gen Param Dict', 'Get Gesture Dict',
        'Set Script',
        'Run SIC',
        'Phase Calibration',
        'Modulation On'
    ]
    cfg.setScriptDir(f'{setting_name}')
    ksp.startUp(cfg)

def set_properties(obj: object, **kwargs):
    print(f"==== Set properties in {obj.__class__.__name__} ====")
    for k, v in kwargs.items():
        if not hasattr(obj, k):
            print(f'Attribute "{k}" not in {obj.__class__.__name__}.')
            continue
        setattr(obj, k, v)
        print(f'Attribute "{k}", set "{v}"')


# ---------- 3D CNN（兩類輸出） ----------
class Gesture3DCNN(nn.Module):
    def __init__(self, num_classes=2):  # 兩類（BG, Target）
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(2, 32, 3), nn.ReLU(), nn.MaxPool3d(2), nn.BatchNorm3d(32),
            nn.Conv3d(32, 64, 3), nn.ReLU(), nn.MaxPool3d(2), nn.BatchNorm3d(64),
            nn.Conv3d(64,128, 3), nn.ReLU(), nn.MaxPool3d(2), nn.BatchNorm3d(128),
        )
        self.pool = nn.AdaptiveAvgPool3d((1,1,1))
        self.classifier = nn.Sequential(
            nn.Linear(128,128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )
    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# ---------- 權重讀取與相容處理 ----------
def load_model_2class(model: nn.Module, ckpt_path: str, device: torch.device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(ckpt_path)

    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']

    mapped = {}
    for k, v in state.items():
        if k.startswith('fc.'):
            mapped['classifier.' + k[3:]] = v
        else:
            mapped[k] = v

    # 先嘗試大部分權重
    model.load_state_dict(mapped, strict=False)

    header_t_key = 'classifier.3.weight'
    head_b_key = 'classifier.3.bias'
    t = mapped.get(header_t_key, None)
    b = mapped.get(head_b_key, None)

    if t is not None and b is not None:
        out_dim = t.shape[0]
        if out_dim == 2:
            with torch.no_grad():
                model.classifier[3].weight.copy_(t)
                model.classifier[3].bias.copy_(b)
            print('[INFO] Loaded 2-class head from checkpoint.')
        else:
            print(f'[WARN] Unexpected head out_dim={out_dim}, keep random head.')
    else:
        print('[WARN] No head in checkpoint, using random head.')

    model.eval()
    return model


# ---------- 即時推論核心 ----------
class OnlineInferenceContext:
    def __init__(self, model: nn.Module, device: torch.device, window_size: int):
        self.model = model
        self.device = device
        self.window = window_size
        self.buffer = np.zeros((2, 32, 32, self.window), dtype=np.float32)
        self.collected = 0

        self.active = False
        self.last_pred = "Background"
        self.warmup_left = WARMUP_WINDOWS
        self.prob_ema = np.array([1.0, 0.0], dtype=np.float32)  # [bg_prob, tar_prob]

    @staticmethod
    def to_frame(arr) -> np.ndarray:
        x = np.asarray(arr)
        if x.shape == (2, 32, 32):
            pass
        elif x.shape == (32, 32, 2):
            x = np.transpose(x, (2, 0, 1))
        else:
            raise ValueError(f"Unexpected frame shape: {x.shape}")
        return x.astype(np.float32, copy=True)

    def _motion_energy(self) -> float:
        last = self.buffer[..., -1]
        prev = self.buffer[..., -2]
        return float(np.mean(np.abs(last - prev)))

    def _model_infer(self) -> np.ndarray:
        win = np.expand_dims(self.buffer, axis=0)     # (1,2,32,32,T)
        win = np.transpose(win, (0, 1, 4, 2, 3))      # (1,2,T,32,32)
        x = torch.from_numpy(win).float().to(self.device)
        with torch.no_grad():
            logits = self.model(x)                    # (1,2)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        return probs  # e.g. [p_bg, p_wave]

    def push_and_infer(self, frame: np.ndarray):
        # slide window
        self.buffer = np.roll(self.buffer, shift=-1, axis=-1)
        self.buffer[..., -1] = frame
        self.collected += 1

        if self.collected < self.window:
            return None  # 還沒滿窗

        if self.warmup_left > 0:
            self.warmup_left -= 1
            return None

        # motion guard
        motion = self._motion_energy()
        if motion < MOTION_EPS:
            hard = np.array([1.0, 0.0], dtype=np.float32)
            self.prob_ema = (1-EMA_ALPHA)*self.prob_ema + EMA_ALPHA*hard
            return self.prob_ema.copy()

        # normal infer
        probs = self._model_infer()
        self.prob_ema = (1-EMA_ALPHA)*self.prob_ema + EMA_ALPHA*probs
        return self.prob_ema.copy()

    def apply_double_threshold(self, probs: np.ndarray):
        bg, tar = float(probs[0]), float(probs[1])

        # hysteresis active/inactive
        if not self.active:
            if tar >= ENTER_TH:
                self.active = True
        else:
            if tar < EXIT_TH:
                self.active = False

        current = target_gesture if self.active else "Background"
        changed = (current != self.last_pred)
        self.last_pred = current

        # return tuple in GUI format (bg, tar)
        return current, changed, (bg, tar)


# ---------- Updater：餵推論 + GUI + Arduino 觸發 ----------
class InferenceUpdater(Updater):
    def __init__(self, ctx: OnlineInferenceContext, gesture_gui: GestureGUI,
                 stream: str = "feature_map",
                 serial_port: str = ARDUINO_PORT,
                 baudrate: int = ARDUINO_BAUD):
        super().__init__()
        self.ctx = ctx
        self.gui = gesture_gui
        self.stream = stream

        # ====== 嘗試連 Arduino ======
        try:
            print(f"[DEBUG] Trying to open serial port {serial_port} ...")
            self.ser = serial.Serial(serial_port, baudrate, timeout=1)
            time.sleep(2.0)  # 讓 Arduino reset 完
            print(f"[INFO] Connected to Arduino on {serial_port}")
        except Exception as e:
            self.ser = None
            print("[WARN] Could not open serial port to Arduino:", repr(e))

        # 狀態旗標：防止連續觸發
        self.armed = True


    def _send_go(self):
        if self.ser is None:
            print("[WARN] No serial connection; cannot send GO")
            return
        try:
            self.ser.write(b"GO\n")
            self.ser.flush()
            print("[ACTION] Sent GO to Arduino")
        except Exception as e:
            print("[ERROR] Failed to write to Arduino:", repr(e))

    def update(self, res: Results):
        try:
            # 1. 取 radar frame
            if self.stream == "raw_data":
                arr = res['raw_data'].data
            else:
                arr = res['feature_map'].data

            frame = self.ctx.to_frame(arr)
            probs = self.ctx.push_and_infer(frame)  # None or (2,)
            if probs is None:
                return

            # 2. 根據雙閾值狀態
            current, changed, (bg, pat, tar, come) = self.ctx.apply_double_threshold(probs)

            # 3. GUI 更新
            try:
                self.gui.update_probabilities(float(bg),
                                              float(tar),
                                              current)
            except Exception:
                pass

            if changed:
                print(f"[Pred] {current} | BG:{bg:.2f} {target_gesture}:{target_gesture:.2f}")

            # 4. Arduino 觸發邏輯
            # 如果目前允許發射 (armed==True) 且 tar >= TRIGGER_THRESHOLD，送 "GO"
            if self.armed and (tar >= TRIGGER_THRESHOLD):
                self._send_go()
                self.armed = False  # 鎖起來，避免重複狂送

            # 當 tar 掉回低值 (RESET_THRESHOLD) 以下，我們重新上膛
            if tar < RESET_THRESHOLD:
                self.armed = True

        except Exception:
            # 保護，不讓某幀的例外炸整個串流
            pass


# ---------- 主流程 ----------
def main():
    app = QtWidgets.QApplication(sys.argv)

    gui = GestureGUI()
    gui.show()

    def deferred_start():
        try:
            # 初始化雷達
            kgl.setLib()
            connect_device()
            if not os.path.exists(SETTING_FILE):
                QtWidgets.QMessageBox.critical(gui, "Setting 檔不存在", SETTING_FILE)
                return
            run_setting_script(SETTING_FILE)

            # 設定資料流來源
            if STREAM_TYPE == "raw_data":
                kgl.ksoclib.writeReg(0, 0x50000504, 5, 5, 0)
            else:
                kgl.ksoclib.writeReg(1, 0x50000504, 5, 5, 0)

            # 載入模型
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if not os.path.exists(MODEL_PATH):
                QtWidgets.QMessageBox.critical(gui, "找不到模型檔", MODEL_PATH)
                return

            model = Gesture3DCNN(num_classes=2).to(device)
            load_model_2class(model, MODEL_PATH, device)
            print(f"[INFO] model loaded: {MODEL_PATH} | device: {device}")

            # 建立推論 context + updater，同時會開啟 Arduino Serial
            ctx = OnlineInferenceContext(model=model, device=device, window_size=WINDOW_SIZE)
            updater = InferenceUpdater(ctx,
                                       gesture_gui=gui,
                                       stream=STREAM_TYPE,
                                       serial_port=ARDUINO_PORT,
                                       baudrate=ARDUINO_BAUD)

            # Receiver + FRM
            receiver = MultiResult4168BReceiver()
            set_properties(receiver, actions=1, rbank_ch_enable=7, read_interrupt=0, clear_interrupt=0)
            import threading

            FRM.setReceiver(receiver)
            FRM.setUpdater(updater)

            def run_receiver():
                try:
                    FRM.trigger()
                    FRM.start()
                except Exception as e:
                    print("[ERROR] FRM thread exception:", e)

            # 在背景執行 radar receiver，不阻塞 Qt GUI
            threading.Thread(target=run_receiver, daemon=True).start()

            # 防止 GC
            app.ctx = ctx
            app.updater = updater
            app.receiver = receiver
            app.model = model

            print("[INFO] Online inference + Arduino trigger started.")

        except Exception as e:
            QtWidgets.QMessageBox.critical(gui, "初始化失敗", repr(e))

    QtCore.QTimer.singleShot(0, deferred_start)

    def on_quit():
        try:
            FRM.stop()
        except Exception:
            pass
        try:
            kgl.ksoclib.closeDevice()
        except Exception:
            pass
        print("[INFO] Stopped.")

    app.aboutToQuit.connect(on_quit)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

