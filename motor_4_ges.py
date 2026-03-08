# realtime_infer_5class.py
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PySide2 import QtWidgets, QtCore

# ======== Arduino 設定 ========
import serial

ARDUINO_PORT = "COM6"   # <<< 請改成實際的 Arduino COM port，例如 "COM3"
ARDUINO_BAUD = 9600     # <<< 要跟 Arduino 端 Serial.begin(9600) 一樣

# ======== 路徑/參數（請調整） ========
MODEL_PATH   = r"C:\Users\user\Downloads\mmWave\mmWave\radar-gesture-recognition-chore-update-20250815\src\output\models_multi_gesture_5cls\20251206_123820\multi_gesture_5cls_epoch15_3d_cnn_final.pth"
SETTING_FILE = r"C:\Users\user\Downloads\mmWave\mmWave\radar-gesture-recognition-chore-update-20250815\TempParam\K60168-Test-00256-008-v0.0.8-20230717_60cm"

WINDOW_SIZE  = 30
STREAM_TYPE  = "feature_map"  # 或 "raw_data"

# 0: Background, 1: Wave, 2: Patpat, 3: Cover, 4: Come
CLASS_NAMES  = ["Background", "Wave", "Patpat", "Cover", "Come"]

ENTER_TH     = 0.40  # 進入某手勢門檻
EXIT_TH      = 0.20  # 回到 Background 門檻（要 < ENTER_TH）

# ★★★★★ 平滑 + 穩定時間設定 ★★★★★
EMA_ALPHA        = 0.4   # 給 GUI 條狀圖用的平滑係數（越大越跟得上、越小越穩）
STABLE_HOLD_SEC  = 0.5   # 同一手勢連續 >= 0.5 秒才算真正偵測到

# ======== GUI ========
from new_gui import GestureGUI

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


# ---------- 3D CNN ----------
class Gesture3DCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(2, 32, 3), nn.ReLU(), nn.MaxPool3d(2), nn.BatchNorm3d(32),
            nn.Conv3d(32, 64, 3), nn.ReLU(), nn.MaxPool3d(2), nn.BatchNorm3d(64),
            nn.Conv3d(64, 128, 3), nn.ReLU(), nn.MaxPool3d(2), nn.BatchNorm3d(128),
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)  # logits


def _maybe_remap_keys_to_classifier(state: dict) -> dict:
    if any(k.startswith("fc.") for k in state.keys()):
        new_state = {}
        for k, v in state.items():
            if k.startswith("fc."):
                new_state["classifier." + k[3:]] = v
            else:
                new_state[k] = v
        return new_state
    return state


# ---------- 即時推論 Context ----------
class OnlineInferenceContext:
    def __init__(self, model: nn.Module, device: torch.device, window_size: int):
        self.model = model
        self.device = device
        self.window = window_size

        # (2,32,32,T)
        self.buffer = np.zeros((2, 32, 32, self.window), dtype=np.float32)
        self.collected = 0

        # active_cls: None = Background，1~4 = Wave/Patpat/Cover/Come（穩定後才會進來）
        self.active_cls = None
        self.last_label = "Background"

        # ★ 平滑用：GUI 顯示的 smoothed 機率
        self.prob_ema = np.zeros(5, dtype=np.float32)
        self.has_ema = False

        # ★「連續 0.5 秒」判定用候選（用 raw_probs）
        self.candidate_cls = None   # 1~4 或 None
        self.candidate_since = None # time.time()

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

    def _infer_raw_probs(self) -> np.ndarray:
        """
        用 buffer 做一次模型推論，回傳 raw softmax 機率 (5,)。
        """
        win = np.expand_dims(self.buffer, axis=0)      # (1,2,32,32,T)
        win = np.transpose(win, (0, 1, 4, 2, 3))       # (1,2,T,32,32)
        x = torch.from_numpy(win).float().to(self.device)

        with torch.no_grad():
            logits = self.model(x)                     # (1,5)
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()  # (5,)
        return probs

    def push_and_infer(self, frame: np.ndarray):
        """
        回傳: (raw_probs, smooth_probs)
        若 window 未滿 → 回傳 (None, None)
        """
        # 滑動 window
        self.buffer = np.roll(self.buffer, shift=-1, axis=-1)
        self.buffer[..., -1] = frame
        self.collected += 1

        if self.collected < self.window:
            return None, None  # 還沒滿窗

        # 1) raw softmax 機率
        probs_raw = self._infer_raw_probs()  # (5,)

        # 2) EMA 平滑（只給 GUI 用）
        if not self.has_ema:
            self.prob_ema = probs_raw.astype(np.float32)
            self.has_ema = True
        else:
            self.prob_ema = (1.0 - EMA_ALPHA) * self.prob_ema + EMA_ALPHA * probs_raw

        return probs_raw, self.prob_ema.copy()

    def apply_double_threshold(self, probs_raw: np.ndarray):
        """
        用「raw 機率 + 雙閾值 + 0.5 秒穩定」來決定 current gesture。
        probs_raw: (5,)  -> [BG, Wave, Patpat, Cover, Come]
        """
        bg, wave, patpat, cover, come = [float(p) for p in probs_raw]

        gesture_probs   = np.array([wave, patpat, cover, come], dtype=np.float32)  # 0~3
        gesture_indices = np.array([1, 2, 3, 4], dtype=int)                        # 1~4

        now = time.time()

        # ---------- 進入邏輯（目前 active_cls 是 None） ----------
        if self.active_cls is None:
            # 找機率最大的非背景手勢
            top_rel = int(np.argmax(gesture_probs))   # 0~3
            top_idx = int(gesture_indices[top_rel])   # 1~4
            top_prob = float(gesture_probs[top_rel])

            if top_prob >= ENTER_TH:
                # 機率夠高，開始/延續候選
                if self.candidate_cls != top_idx:
                    # 換新候選
                    self.candidate_cls = top_idx
                    self.candidate_since = now
                else:
                    # 同一個候選，累積時間
                    if self.candidate_since is not None and (now - self.candidate_since) >= STABLE_HOLD_SEC:
                        # ★ 同一手勢連續 >= 0.5 秒 → 正式進入 active
                        self.active_cls = top_idx
            else:
                # 掉到 ENTER_TH 以下 → 重置候選
                self.candidate_cls = None
                self.candidate_since = None

        else:
            # ---------- 離開邏輯（目前 active_cls 是某個 1~4） ----------
            cur_prob = float(probs_raw[self.active_cls])
            if cur_prob < EXIT_TH:
                # 機率回到 EXIT_TH 以下 → 回背景
                self.active_cls = None
                self.candidate_cls = None
                self.candidate_since = None

        # ---------- 最終顯示的 label ----------
        if self.active_cls is None:
            current = "Background"
        else:
            current = CLASS_NAMES[self.active_cls]

        changed = (current != self.last_label)
        self.last_label = current

        # 回傳 current + 是否改變
        return current, changed


# ---------- Updater ----------
class InferenceUpdater(Updater):
    def __init__(self, ctx: OnlineInferenceContext, gui: GestureGUI,
                 stream: str = "feature_map", ser=None):
        super().__init__()
        self.ctx = ctx
        self.gui = gui
        self.stream = stream
        self.ser = ser  # Arduino serial 物件

    def _send_to_arduino(self, cmd: str):
        """
        傳一行指令給 Arduino，例如 "TURNON\n" 或 "LEFT\n"
        """
        if self.ser is None:
            return
        try:
            line = (cmd.strip() + "\n").encode("utf-8")
            self.ser.write(line)
            # 可選：這行會顯示送了什麼命令
            print(f"[Arduino] send: {cmd}")
        except Exception as e:
            print("[Arduino] write error:", repr(e))

    def update(self, res: Results):
        try:
            if self.stream == "raw_data":
                arr = res["raw_data"].data
            else:
                arr = res["feature_map"].data

            frame = self.ctx.to_frame(arr)
            probs_raw, probs_smooth = self.ctx.push_and_infer(frame)

            if probs_raw is None or probs_smooth is None:
                # 還在 warm-up（window 未滿），全部顯示 0
                try:
                    self.gui.update_probabilities(0.0, 0.0, 0.0, 0.0, 0.0, "Background")
                except Exception:
                    pass
                return

            # 偵測邏輯用 raw 機率（反應快 + 配合 0.5 秒穩定）
            current, changed = self.ctx.apply_double_threshold(probs_raw)

            # 條狀圖用 smooth 機率（視覺上比較滑順）
            bg, wave, patpat, cover, come = [float(p) for p in probs_smooth]

            try:
                self.gui.update_probabilities(bg, wave, patpat, cover, come, current)
            except Exception:
                pass

            if changed:
                br, wr, pr, cr, mr = [float(p) for p in probs_raw]
                print(
                    f"[Pred] {current} | "
                    f"raw BG:{br:.2f} Wave:{wr:.2f} Patpat:{pr:.2f} "
                    f"Cover:{cr:.2f} Come:{mr:.2f}"
                )

                # ===== Arduino 指令對應 =====
                if current == "Come":
                    self._send_to_arduino("TURNON")
                elif current == "Patpat":
                    self._send_to_arduino("LEFT")
                elif current == "Cover":
                    self._send_to_arduino("RIGHT")
                elif current == "Wave":
                    self._send_to_arduino("OFF")

        except Exception:
            # 單一 frame 出錯就略過，避免整個接收停掉
            pass


# ---------- 主程式 ----------
def main():
    app = QtWidgets.QApplication(sys.argv)

    gui = GestureGUI()
    gui.show()

    def deferred_start():
        try:
            # 雷達初始化
            kgl.setLib()
            connect_device()

            if not os.path.exists(SETTING_FILE):
                QtWidgets.QMessageBox.critical(gui, "Setting 檔不存在", SETTING_FILE)
                return
            run_setting_script(SETTING_FILE)

            # 切換輸出源
            if STREAM_TYPE == "raw_data":
                kgl.ksoclib.writeReg(0, 0x50000504, 5, 5, 0)
            else:
                kgl.ksoclib.writeReg(1, 0x50000504, 5, 5, 0)

            # 模型
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if not os.path.exists(MODEL_PATH):
                QtWidgets.QMessageBox.critical(gui, "找不到模型檔", MODEL_PATH)
                return

            model = Gesture3DCNN(num_classes=5).to(device)
            state = torch.load(MODEL_PATH, map_location=device)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            state = _maybe_remap_keys_to_classifier(state)
            model.load_state_dict(state, strict=True)
            model.eval()
            print(f"[INFO] model loaded: {MODEL_PATH} | device: {device}")

            # 打開 Arduino Serial（失敗就只是沒連上，不影響 mmWave）
            ser = None
            try:
                ser = serial.Serial(ARDUINO_PORT, ARDUINO_BAUD, timeout=0.1)
                print(f"[INFO] Arduino connected on {ARDUINO_PORT} @ {ARDUINO_BAUD}")
            except Exception as e:
                print("[WARN] cannot open Arduino serial:", repr(e))

            # ==== 從 Arduino 讀回訊息，印在 Python 視窗 ====
            if ser is not None:
                def poll_arduino():
                    try:
                        line = ser.readline().decode("utf-8", errors="ignore").strip()
                        if line:
                            print("[Arduino]", line)
                    except Exception as e:
                        print("[Arduino] read error:", repr(e))

                arduino_timer = QtCore.QTimer()
                arduino_timer.timeout.connect(poll_arduino)
                arduino_timer.start(100)  # 每 100 ms 讀一次
                # 把 timer 掛在 app 上避免被 GC
                app.arduino_timer = arduino_timer

            # 推論 context & updater
            ctx = OnlineInferenceContext(model=model, device=device, window_size=WINDOW_SIZE)
            updater = InferenceUpdater(ctx, gui=gui, stream=STREAM_TYPE, ser=ser)

            # Receiver + FRM
            receiver = MultiResult4168BReceiver()
            set_properties(receiver,
                           actions=1,
                           rbank_ch_enable=7,
                           read_interrupt=0,
                           clear_interrupt=0)
            FRM.setReceiver(receiver)
            FRM.setUpdater(updater)
            FRM.trigger()
            FRM.start()

            # 綁到 app 避免被 GC
            app.ctx = ctx
            app.updater = updater
            app.receiver = receiver
            app.model = model
            app.arduino_serial = ser

            print("[INFO] Online 5-gesture inference with GUI started.")

        except Exception as e:
            QtWidgets.QMessageBox.critical(gui, "初始化失敗", repr(e))

    # Qt 事件圈啟動後再做硬初始化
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

        # 關閉 Arduino Serial
        ser = getattr(app, "arduino_serial", None)
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass

        print("[INFO] Stopped.")

    app.aboutToQuit.connect(on_quit)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
