import os
import h5py
import numpy as np

#設定路徑 & 名稱: 預資料路徑、處理好的資料路徑、檔案名稱
DATA_DIR = r'C:\Users\user\Downloads\mmWave\mmWave\Collect_RDI\Collect_RDI\Record\RDIPHD\1109_wave_fast_mixed_val_converted'
PROCESSED_DATA_DIR = os.path.join('data', '1109_wave_fast_mixed_val_processed_data_converted')
PROCESSED_DATA_FILE = os.path.join(PROCESSED_DATA_DIR, '1109_wave_fast_mixed_val_processed_data_converted.npz')

#判斷有沒有子0資料夾: 有 -> 多種手勢，無 -> 單一手勢
def list_h5_with_labels(root):
    #把 root 底下的資料夾弄成list，isdir 是確認是否為資料夾
    subs = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    #用來分類等等(路徑, 手勢)
    pairs = []

    #如果 subs 有東西
    if subs:
        for sub in subs:
            subdir = os.path.join(root, sub)
            for fn in os.listdir(subdir):
                if fn.lower().endswith('.h5'):
                    pairs.append((os.path.join(subdir, fn), sub))
    else:
        gesture_name = os.path.basename(root.rstrip("\\/")) #去除最後多餘的「\」跟「/」，然後取最後一層資料夾的名字做為動作
        for fn in os.listdir(root):
            if fn.lower().endswith('.h5'):
                pairs.append((os.path.join(root, fn), gesture_name))
    return pairs

#找 DS1 跟 label
def load_h5_file(file_path):
    with h5py.File(file_path, 'r') as f:
        if 'DS1' not in f:
            raise KeyError(f"{file_path} 缺少 'DS1'")

        #找出 DS1，並且改成 float32
        ds1 = np.array(f['DS1'], dtype=np.float32)

        #找出 label，並改成 int32(就是錄製中按 1 的 frame)
        key = 'LABEL' if 'LABEL' in f else ('label' if 'label' in f else None)
        if key is None:
            raise KeyError(f"{file_path} 缺少 'LABEL' 或 'label'")
        label = np.array(f[key]).astype(np.int32).squeeze() #把維度為 1 的壓縮掉
        label = np.ravel(label) #攤平

    return ds1, label

def generate_ground_truth(padded_label, gesture_idx_with_bg, total_classes):
    T = padded_label.shape[0] #取有幾個frame，.shape 會給一個 (T,)，[0] 表示取 T
    gt = np.zeros((T, total_classes), dtype=np.float32) #建立一個 (T,classes) 的二維矩陣

    idx = np.where(padded_label == 1)[0] #找哪幾個 frame 是 1，.where 會回傳 (array,dtype)，[0] 是取 array
    if idx.size == 0: #表示沒有任何標記 1 的地方 (沒有任何手勢，都是背景)
        gt[:, 0] = 1.0  #把 gt 標記一下，全部都是 BG
        return gt

    # .diff 是在找兩兩之間的差值是否相同(判斷連續)，會回傳 (array, dtype)
    # 如果是第 n 跟 第 n+1 之間要切開，array 會存 n
    # [0] 是表示要娶 array
    # +1 是為了等等 split
    splits = np.where(np.diff(idx) > 1)[0] + 1
    for seg in np.split(idx, splits):
        if seg.size == 0:
            continue
        s, e = seg[0], seg[-1]
        L = e - s + 1
        c = L // 2
        x = np.arange(L) - c
        sigma = max(L / 6.0, 1e-6)
        g = np.exp(-0.5 * (x / sigma) ** 2).astype(np.float32)
        g /= g.max()
        gt[s:e+1, gesture_idx_with_bg] = g

    others = gt[:, 1:].sum(axis=1)
    gt[:, 0] = np.clip(1.0 - others, 0.0, 1.0)
    return gt

#主函式
def process_data():
    pairs = list_h5_with_labels(DATA_DIR)
    if not pairs:
        raise RuntimeError(f"在 {DATA_DIR} 找不到任何 .h5 檔（也可能全都放在別層資料夾）。")

    # 建立手勢名集合（不含背景）
    gesture_names = sorted({g for _, g in pairs})
    gesture_to_label = {g: i + 1 for i, g in enumerate(gesture_names)}  # 背景=0，手勢1起編
    total_classes = 1 + len(gesture_names)

    print(f"偵測到手勢類別（不含背景）: {gesture_names}")
    print(f"類別映射（背景=0）: {gesture_to_label}")
    print(f"總類別數 (含背景): {total_classes}")

    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    # 先讀一遍，找出 max_length
    all_loaded = []
    max_length = 0
    for fp, gname in pairs:
        ds1, label = load_h5_file(fp)
        if ds1.size == 0:
            print(f"略過（DS1 空）: {fp}")
            continue
        T = ds1.shape[-1]
        max_length = max(max_length, T)
        all_loaded.append((fp, gname, ds1, label))

    if not all_loaded:
        raise RuntimeError("所有檔案都被略過（可能 DS1 為空或讀取失敗）。")

    print(f"樣本數: {len(all_loaded)}，max_length = {max_length}")

    features_padded = []
    labels_padded = []
    ground_truths_padded = []

    for fp, gname, ds1, label in all_loaded:
        # pad DS1 on time axis
        pad_t = max_length - ds1.shape[-1]
        pad_width = [(0, 0)] * ds1.ndim
        pad_width[-1] = (0, pad_t)
        ds1_padded = np.pad(ds1, pad_width, mode='constant', constant_values=0)

        # pad label
        plabel = np.zeros((max_length,), dtype=np.int32)
        L = min(len(label), max_length)
        plabel[:L] = label[:L]

        # GT：背景=0，手勢= gesture_to_label[gname]
        gt = generate_ground_truth(plabel, gesture_to_label[gname], total_classes)

        features_padded.append(ds1_padded.astype(np.float32))
        labels_padded.append(plabel)
        ground_truths_padded.append(gt)

    features_padded = np.asarray(features_padded, dtype=np.float32)
    labels_padded = np.asarray(labels_padded, dtype=np.int32)
    ground_truths_padded = np.asarray(ground_truths_padded, dtype=np.float32)

    # 基本檢查
    n = features_padded.shape[0]
    assert n > 0 and max_length > 0, "產生空陣列，請檢查資料來源。"
    assert ground_truths_padded.shape == (n, max_length, total_classes), \
        f"GT shape = {ground_truths_padded.shape}, 預期 {(n, max_length, total_classes)}"

    np.savez(
        PROCESSED_DATA_FILE,
        features=features_padded,
        labels=labels_padded,
        ground_truths=ground_truths_padded,
        class_names=np.array(['__background__'] + gesture_names, dtype=object),
    )

    print("======== 生成完成 ========")
    print(f"Saved to: {PROCESSED_DATA_FILE}")
    print(f"features shape     : {features_padded.shape}")
    print(f"labels shape       : {labels_padded.shape}")
    print(f"ground_truths shape: {ground_truths_padded.shape}")
    print(f"class_names        : {['__background__'] + gesture_names}")

if __name__ == '__main__':
    process_data()