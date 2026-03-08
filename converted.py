import os
import h5py
import numpy as np

#設定輸入輸出資料夾路徑
input_dir = r"C:\Users\user\Downloads\mmWave\mmWave\Collect_RDI\Collect_RDI\Record\RDIPHD\1109_wave_fast_mixed_val"
output_dir = r"C:\Users\user\Downloads\mmWave\mmWave\Collect_RDI\Collect_RDI\Record\RDIPHD\1109_wave_fast_mixed_val_converted"

#確保要存檔案的資料夾存在，不存在就開一個新的資料夾
def ensure_parent_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

#複製過去就對了
def copy_attrs(src_obj, dst_obj):
    for k, v in src_obj.attrs.items():
        dst_obj.attrs[k] = v

#開 dataset
def create_dataset_like(dst_group, name, src_ds, data):
    kwargs = {}

    #盡量保留壓縮與區塊配置（有些來源設定可能 None -> 直接略過即可）
    try:
        if src_ds.compression is not None:
            kwargs['compression'] = src_ds.compression
        if src_ds.compression_opts is not None:
            kwargs['compression_opts'] = src_ds.compression_opts
        if src_ds.shuffle is not None:
            kwargs['shuffle'] = src_ds.shuffle
        if src_ds.fletcher32 is not None:
            kwargs['fletcher32'] = src_ds.fletcher32
        if src_ds.chunks is not None:
            kwargs['chunks'] = src_ds.chunks
    except Exception:
        #某些 h5py 版本或檔案屬性可能取不到，就不要帶
        kwargs = {}

    try:
        dst_ds = dst_group.create_dataset(name, data=data, **kwargs)
    except Exception:
        #如果帶參數失敗，退回最簡建立法
        dst_ds = dst_group.create_dataset(name, data=data)

    return dst_ds

#複製，轉型態，統計
def copy_group_recursive(src_group, dst_group, stats):
    #先複製群組屬性
    copy_attrs(src_group, dst_group)

    #".h5 的 group" -> 開一個新的，然後複製過去
    #".h5 的 dataset" -> 把 float16 轉成 float32
    #統計結果
    for name, obj in src_group.items():
        if isinstance(obj, h5py.Group): #主要是處理結構
            new_grp = dst_group.create_group(name)
            copy_group_recursive(obj, new_grp, stats)
        elif isinstance(obj, h5py.Dataset): #主要是處裡裡面的資料
            data = obj[()]  # 讀資料
            orig_dtype = str(data.dtype) #為了做統計所以紀錄
            if data.dtype == np.float16:
                data = data.astype(np.float32)
                stats['converted_float16_to_float32'] += 1
            else:
                stats['copied_without_change'] += 1

            #開一個新的 dataset，把轉好的東西複製過去
            dst_ds = create_dataset_like(dst_group, name, obj, data)
            copy_attrs(obj, dst_ds)

            #統計
            stats['datasets_total'] += 1
            stats['bytes_written'] += data.nbytes
            stats['by_dtype'][orig_dtype] = stats['by_dtype'].get(orig_dtype, 0) + 1

#convert
def convert_one_file(input_path: str, output_path: str):
    ensure_parent_dir(output_path)

    stats = {
        'datasets_total': 0,
        'converted_float16_to_float32': 0,
        'copied_without_change': 0,
        'bytes_written': 0,
        'by_dtype': {}
    }

    #讀 input 檔案，寫 output 出去
    with h5py.File(input_path, 'r') as f_in, h5py.File(output_path, 'w') as f_out:
        # 根層（/）本身沒有名稱可複製，所以直接遞迴複製內容
        copy_group_recursive(f_in, f_out, stats)

    return stats

#確定是不是 ".h5" or ".hdf5" 檔案
def is_h5_file(filename: str):
    low = filename.lower()
    return low.endswith('.h5') or low.endswith('.hdf5')

#主函式
def main():
    #確認Input_dir存在
    if not os.path.isdir(input_dir):
        raise NotADirectoryError(f"找不到資料夾：{input_dir}")

    #收集所有要處理的 h5 檔（含子資料夾）
    to_process = []
    #os.walk 會給出 3 個東西: 此資料夾絕對路徑(root)、底下子資料夾名稱 list(_)、底下檔案名稱 list(files)
    for root, _, files in os.walk(input_dir):
        for fn in files:
            if is_h5_file(fn): #只篩選".h5"的檔案
                src = os.path.join(root, fn) #拼出絕對路徑
                rel = os.path.relpath(src, input_dir) #相對於 Input_dir 的路徑
                dst = os.path.join(output_dir, rel) #輸出檔的完整路徑
                to_process.append((src, dst)) #把 tuple 家道 list 裡面

    #此 list 為空表示沒資料
    if not to_process:
        print(f"在 {input_dir} 沒有找到任何 .h5/.hdf5 檔案。")
        return

    print(f"將處理 {len(to_process)} 個檔案…")
    #用一個字典紀錄：檔案數量、
    grand = {
        'files': 0,
        'datasets_total': 0,
        'converted_float16_to_float32': 0,
        'copied_without_change': 0,
        'bytes_written': 0,
        'by_dtype': {}
    }

    for src, dst in to_process:
        print(f"\n➡️  轉換：{src}")
        file_stats = convert_one_file(src, dst)
        print(f"    ✅ 輸出：{dst}")
        print(f"    - datasets：{file_stats['datasets_total']}")
        print(f"    - float16→float32：{file_stats['converted_float16_to_float32']}")
        print(f"    - unchanged：{file_stats['copied_without_change']}")
        print(f"    - bytes_written：{file_stats['bytes_written']:,}")
        print(f"    - dtypes：{file_stats['by_dtype']}")

        #總統計
        grand['files'] += 1
        grand['datasets_total'] += file_stats['datasets_total']
        grand['converted_float16_to_float32'] += file_stats['converted_float16_to_float32']
        grand['copied_without_change'] += file_stats['copied_without_change']
        grand['bytes_written'] += file_stats['bytes_written']
        for k, v in file_stats['by_dtype'].items():
            grand['by_dtype'][k] = grand['by_dtype'].get(k, 0) + v

    #總輸出整理
    print("\n================= 總結 =================")
    print(f"處理檔案數：{grand['files']}")
    print(f"總 datasets：{grand['datasets_total']}")
    print(f"float16→float32 總數：{grand['converted_float16_to_float32']}")
    print(f"未變更複製 總數：{grand['copied_without_change']}")
    print(f"總寫入位元組：{grand['bytes_written']:,}")
    print(f"dtype 統計：{grand['by_dtype']}")
    print("🎉 全部轉換完成！")

if __name__ == "__main__":
    main()
