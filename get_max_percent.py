import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PySide2 import QtWidgets, QtCore

# ======== 路徑/參數（請視需要調整） ========
# 建議改成你們實際模型檔位置（例如你上傳的 /mnt/data/1010_2_3d_cnn_model_converted.pth 對應的 Windows 路徑）
MODEL_PATH   = r"C:\Users\user\Downloads\mmWave\mmWave\radar-gesture-recognition-chore-update-20250815\src\output\models\20251129_175035\run_with_walk_negative_final.pth"
SETTING_FILE = r"C:\\Users\\user\\Downloads\\mmWave\\mmWave\\radar-gesture-recognition-chore-update-20250815\\TempParam\\K60168-Test-00256-008-v0.0.8-20230717_60cm"

WINDOW_SIZE      = 30         # 滑動視窗幀數
STREAM_TYPE      = "feature_map"  # 或 "raw_data" ; 請與訓練一致
CLASS_NAMES      = ["__background__", "1010_2_wave_right"]

# 狀態/門檻參數（可微調）
ENTER_TH         = 0.02       # 進入 Wave 門檻
EXIT_TH          = 0.01       # 回到 Background 門檻（要 < ENTER_TH）
WARMUP_WINDOWS   = 3          # 滿窗後再多丟幾個視窗當暖機
MOTION_EPS       = 1e-3       # 靜止保護門檻（依據你們 features 量級視情況調整）
EMA_ALPHA        = 0.10       # 機率指數平滑係數

# 若遇到 4 類舊權重，需要切到 2 類時用的原始類別順序參考
ORIG_4CLS_LABELS = ["background", "patpat", "come", "wavewave"]

# ======== 你的 GUI 元件 ========
# 需提供 gesture_gui_pyside.py，且類別有 update_probabilities(bg, pat, wave, come, current)
from gpt_gesture import GestureGUI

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
    def __init__(self, num_classes=2):  # 兩類（BG, Wave）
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
        return self.classifier(x)   # logits（推論時再 softmax）

# ---------- 權重讀取與相容處理 ----------
def load_model_2class(model: nn.Module, ckpt_path: str, device: torch.device):
    """載入 checkpoint 並盡量相容不同鍵名/類數情境。
    - 若 ckpt 只有 2 類，直接載入。
    - 若 ckpt 有 4 類（background, patpat, come, wavewave），切成 (BG, Wave)。
    - 若鍵名是 fc.*，會轉為 classifier.*。
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(ckpt_path)

    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']

    # 轉 fc.* -> classifier.*（相容舊鍵名）
    mapped = {}
    for k, v in state.items():
        if k.startswith('fc.'):
            mapped['classifier.' + k[3:]] = v
        else:
            mapped[k] = v

    # 先嘗試直接載入（嚴格 false，避免 size mismatch）
    missing_unloaded = model.load_state_dict(mapped, strict=False)

    # 檢查最後一層是否已經正確為 2 類
    head_w_key = 'classifier.3.weight'
    head_b_key = 'classifier.3.bias'
    w = mapped.get(head_w_key, None)
    b = mapped.get(head_b_key, None)

    if w is not None and b is not None:
        out_dim = w.shape[0]
        if out_dim == 2:
            # 權重已經是兩類，覆寫回模型（確保 head 也載入成功）。
            with torch.no_grad():
                model.classifier[3].weight.copy_(w)
                model.classifier[3].bias.copy_(b)
            print('[INFO] Loaded 2-class head from checkpoint.')
        elif out_dim == 4:
            # 需要從 4 類切成 (BG, Wave)
            try:
                idx_bg = ORIG_4CLS_LABELS.index('background')
                idx_wave = ORIG_4CLS_LABELS.index('wavewave')
                w2 = w[[idx_bg, idx_wave], :].clone()
                b2 = b[[idx_bg, idx_wave]].clone()
                with torch.no_grad():
                    model.classifier[3].weight.copy_(w2)
                    model.classifier[3].bias.copy_(b2)
                print('[INFO] Sliced 4->2 head (BG+Wave).')
            except Exception as e:
                print('[WARN] Failed to slice 4->2 head, keep random head:', repr(e))
        else:
            print(f'[WARN] Unexpected head out_dim={out_dim}, keep random head.')
    else:
        print('[WARN] Head not found in checkpoint, backbone loaded; head stays random.')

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

        # 狀態機 + 濾波
        self.active = False
        self.last_pred = "Background"
        self.warmup_left = WARMUP_WINDOWS
        self.prob_ema = np.array([1.0, 0.0], dtype=np.float32)  # 初始偏向 BG

        self.current_wave_max = 0.0  # 目前這一段 active 的最大值
        self.wave_peaks = []
        self.wave_count = 0

    @staticmethod
    def to_frame(arr) -> np.ndarray:
        x = np.asarray(arr)
        # 支援 (2,32,32) 或 (32,32,2)
        if x.shape == (2, 32, 32):
            pass
        elif x.shape == (32, 32, 2):
            x = np.transpose(x, (2, 0, 1))
        else:
            raise ValueError(f"Unexpected frame shape: {x.shape}")
        return x.astype(np.float32, copy=True)

    def _motion_energy(self) -> float:
        # 最近兩幀差的平均絕對值，當作簡單的運動能量判斷
        last = self.buffer[..., -1]
        prev = self.buffer[..., -2]
        return float(np.mean(np.abs(last - prev)))

    def _model_infer(self) -> np.ndarray:
        # (2,32,32,T) -> (1,2,T,32,32)
        win = np.expand_dims(self.buffer, axis=0)
        win = np.transpose(win, (0, 1, 4, 2, 3))
        x = torch.from_numpy(win).float().to(self.device)
        with torch.no_grad():
            logits = self.model(x)  # (1,2)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        return probs  # [p_bg, p_wave]

    def push_and_infer(self, frame: np.ndarray):
        # 滑動與塞入
        self.buffer = np.roll(self.buffer, shift=-1, axis=-1)
        self.buffer[..., -1] = frame
        self.collected += 1
        if self.collected < self.window:
            return None  # 還沒滿窗

        # 暖機（滿窗後再多丟幾個窗）
        if self.warmup_left > 0:
            self.warmup_left -= 1
            return None

        # 靜止保護：若近兩幀幾乎沒有動作，直接回 BG
        motion = self._motion_energy()
        if motion < MOTION_EPS:
            hard = np.array([1.0, 0.0], dtype=np.float32)
            self.prob_ema = (1 - EMA_ALPHA) * self.prob_ema + EMA_ALPHA * hard
            probs_out = self.prob_ema.copy()
        else:
            # 正常推論
            probs = self._model_infer()
            # 機率平滑（EMA）
            self.prob_ema = (1 - EMA_ALPHA) * self.prob_ema + EMA_ALPHA * probs
            probs_out = self.prob_ema.copy()

        return probs_out

    def apply_double_threshold(self, probs: np.ndarray):
        # 兩類解讀：BG=0, Wave=1
        bg, wave = float(probs[0]), float(probs[1])

        # 先記住更新前的狀態
        prev_active = self.active

        # 狀態機：雙閾值
        if not self.active:
            if wave >= ENTER_TH:
                self.active = True
        else:
            if wave < EXIT_TH:
                self.active = False

        current = "Wave" if self.active else "Background"
        changed = (current != self.last_pred)
        self.last_pred = current

        # 👉 這裡處理「每一次揮手的最大值」
        if self.active:
            # 現在在 Wave 狀態
            if not prev_active:
                # 剛從 Background 進來 → 開啟新一段，重置 peak
                self.current_wave_max = wave
            else:
                # 一直在 Wave → 更新這一段的最大值
                if wave > self.current_wave_max:
                    self.current_wave_max = wave
        else:
            # 現在在 Background
            if prev_active:
                # 剛從 Wave 退回 Background → 結束一個手勢，記錄 peak
                self.wave_peaks.append(self.current_wave_max)
                self.wave_count += 1
                print(f"[GESTURE #{self.wave_count}] Wave peak prob: {self.current_wave_max:.3f}")
                self.current_wave_max = 0.0

        # 符合 GUI 介面順序 (bg, pat, wave, come)
        return current, changed, (bg, 0.0, wave, 0.0)

# ---------- Updater：把 Results 餵進推論 + 更新 GUI ----------
class InferenceUpdater(Updater):
    def __init__(self, ctx: OnlineInferenceContext, gesture_gui: GestureGUI, stream: str = "feature_map"):
        super().__init__()
        self.ctx = ctx
        self.gui = gesture_gui
        self.stream = stream

    def update(self, res: Results):
        try:
            if self.stream == "raw_data":
                arr = res['raw_data'].data
            else:
                arr = res['feature_map'].data

            frame = self.ctx.to_frame(arr)                  # (2,32,32) float32
            probs = self.ctx.push_and_infer(frame)          # None 或 (2,)
            if probs is None:
                return

            current, changed, (bg, pat, wave, come) = self.ctx.apply_double_threshold(probs)

            # --- 更新 GUI ---
            try:
                self.gui.update_probabilities(float(bg), float(pat), float(wave), float(come), current)
            except Exception:
                pass  # GUI 更新失敗不影響接收

            if changed:
                print(f"[Pred] {current} | BG:{bg:.2f} Wave:{wave:.2f}")

        except Exception as e:
            # 有些 frame 可能資料格式不一，避免卡住接收
            # print('[Updater] Exception:', repr(e))
            pass

# ---------- 主流程 ----------

def main():
    app = QtWidgets.QApplication(sys.argv)

    # 1) 先把 GUI 起來
    gui = GestureGUI()
    gui.show()

    # 2) 把重初始化延後到事件圈啟動後（避免閃退）
    def deferred_start():
        try:
            # 2a) 雷達/設定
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

            # 2b) 模型（兩類）
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if not os.path.exists(MODEL_PATH):
                QtWidgets.QMessageBox.critical(gui, "找不到模型檔", MODEL_PATH)
                return

            model = Gesture3DCNN(num_classes=2).to(device)
            load_model_2class(model, MODEL_PATH, device)
            print(f"[INFO] model loaded: {MODEL_PATH} | device: {device}")

            # 2c) 推論 context + updater
            ctx = OnlineInferenceContext(model=model, device=device, window_size=WINDOW_SIZE)
            updater = InferenceUpdater(ctx, gesture_gui=gui, stream=STREAM_TYPE)

            # 2d) Receiver + FRM
            receiver = MultiResult4168BReceiver()
            set_properties(receiver, actions=1, rbank_ch_enable=7, read_interrupt=0, clear_interrupt=0)
            FRM.setReceiver(receiver)
            FRM.setUpdater(updater)
            FRM.trigger()
            FRM.start()

            # 綁到 app 避免 GC
            app.ctx = ctx
            app.updater = updater
            app.receiver = receiver
            app.model = model

            print("[INFO] Online inference with GUI started.")
        except Exception as e:
            QtWidgets.QMessageBox.critical(gui, "初始化失敗", repr(e))

    QtCore.QTimer.singleShot(0, deferred_start)

    def on_quit():
        try:
            ctx = getattr(app, "ctx", None)
            if ctx is not None:
                # 如果程式結束時剛好還在 Wave 狀態，把最後一段也補記錄
                if ctx.active and ctx.current_wave_max > 0.0:
                    ctx.wave_peaks.append(ctx.current_wave_max)

                print("[SUMMARY] Wave peaks:")
                for i, v in enumerate(ctx.wave_peaks, 1):
                    print(f"{v:.3f}")
        except Exception:
            pass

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