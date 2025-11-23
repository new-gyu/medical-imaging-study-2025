"""
Task: Global HistEq for Medical-like Images
    
- **内容**
    コントラストの低いグレースケール画像（ファントムでも既存画像でも可）に対して、
    1. 自作のヒストグラム平坦化（CDFを用いたLUT生成）
    2. （できれば）OpenCVなど既存実装との結果比較
        を行い、Before/After のヒストグラムと画像を比較する。
        
- **成果物（定量化）**
    - 元画像＋HistEq後の画像：**2枚**
    - ヒストグラム（Before / After）：**2枚**
    - RMSコントラスト（標準偏差）のBefore/Afterを出力した**数値結果 1セット**

- **難易度**    
    **Normal〜Hard**（CDF実装の部分が少しだけテクニカル）

author: new-gyu
date: 2025-11-23
study-week: 01
"""
import sys
from pathlib import Path
import numpy as np
from pydicom import dcmread
import matplotlib.pyplot as plt

def load_image(img_path: Path) -> np.ndarray:
    """
    画像の読み込み
    study points:
    - DICOM画像の読み込みに対応（単一ファイル or ディレクトリ内の全DICOMファイル）
    - pixel_arrayが利用できない場合のフォールバック対応
    """
    # DICOM画像かどうかの判定（DICOM画像のみを今回対象とする）
    if not img_path.exists():
        raise FileNotFoundError(f"Path does not exist: {img_path}")

    # If a single file is given, read and return its pixel array
    if img_path.is_file():
        if img_path.suffix.lower() != ".dcm":
            print(f"[WARNING] Input path ({str(img_path)}) does not have .dcm extension.")
        # print(f"[INFO] Loading {str(img_path)}...")
        ds = dcmread(str(img_path))
        print(f"Patient ID         : {ds.get('PatientID', 'Unknown')}")
        try:
            pixel_array = ds.pixel_array
        except Exception:
            # Fallback to raw PixelData if pixel_array is not available
            pixel_array = np.frombuffer(ds.PixelData, dtype=np.uint16)
        return pixel_array

    # If a directory is given, find all .dcm files and read them
    if img_path.is_dir():
        dicom_files = sorted([p for p in img_path.rglob("*") if p.is_file() and p.suffix.lower() == ".dcm"])
        if not dicom_files:
            raise FileNotFoundError(f"No .dcm files found in directory: {img_path}")

        images = []
        for p in dicom_files:
            print(f"[INFO] Loading {str(p)}...")
            ds = dcmread(str(p))
            try:
                img = ds.pixel_array
            except Exception:
                img = np.frombuffer(ds.PixelData, dtype=np.uint16)
            images.append(img)

        # Stack along first axis; if images have different shapes, return list instead
        shapes = {tuple(im.shape) for im in images}
        if len(shapes) == 1:
            return np.stack(images, axis=0)
        else:
            print("[WARNING] DICOM files have varying shapes; returning list of arrays.")
            return images

    raise ValueError(f"Unsupported path type: {img_path}")


def global_histeq(img: np.ndarray) -> np.ndarray:
    """
    ヒストグラム平坦化の実行
    study points:
    - 画像を0-255の範囲に正規化してからヒストグラム計算する
    - 0でない最小のCDF値を用いてCDFを正規化する
    - 一旦uint8に変換してLUTを作成し、元のデータ型に戻す
    - LUT作成後に丸め込みをし、uint8に変換する
    - 範囲が決まっている適用の前にはクリップ処理を入れる
    """
    # 画像を0-255の範囲に正規化してからヒストグラム計算
    # hist_before, _ = np.histogram(img.flatten(), bins=256, range=(0, 256))
    v_min = img.min()
    v_max = img.max()
    if v_max == v_min:
        print("[WARNING] Image has constant value; returning original image.")
        return img.copy()
    img_norm = (img - v_min) / (v_max - v_min) # 0～1に正規化
    img_uint8 = np.round(img_norm * 255).astype(np.uint8)
    # ヒストグラム計算
    hist, _ = np.histogram(img_uint8.flatten(), bins=256, range=(0, 256))
    # 累積分布関数CDFを求める
    cdf = hist.cumsum()
    cdf = cdf / cdf[-1]  # 正規化
    # 0でない最小のCDF値を用いて正規化
    cdf_nonzero_min = cdf[cdf > 0].min()
    cdf_normalized = (cdf - cdf_nonzero_min) / (1 - cdf_nonzero_min) # 正規化
    cdf_normalized = np.clip(cdf_normalized, 0, 1)
    # uint8のLUTを作成
    Lut = np.round(cdf_normalized * (256 - 1)).astype(np.uint8)
    eq_uint8 = Lut[img_uint8].astype(img.dtype)

    eq_norm = eq_uint8.astype(np.float32) / 255.0
    eq_img = ((eq_norm * (v_max - v_min)) + v_min).astype(img.dtype)

    return eq_img

def save_before_after_images(img_before, img_after, output_path:Path) -> None:
    """
    平坦化前後の画像とそのヒストグラムを保存
    study points:
    - ヒストグラム表示時の範囲を両画像の最小・最大値に合わせる
    """
    if not output_path.exists():
        output_path.mkdir(parents=True, exist_ok=True)

    v_min = float(np.min(img_before))
    v_max = float(np.max(img_before))
    if v_min == v_max:
        print("[WARNING] Image has constant value; cannot display histogram.")
    
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4),
        constrained_layout=True
    )
    ax1, ax2 = axes

    im1 = ax1.imshow(img_before, cmap='gray', vmin=v_min, vmax=v_max)
    ax1.set_title("Before Histogram Equalization")
    ax1.axis('off')

    im2 = ax2.imshow(img_after, cmap='gray', vmin=v_min, vmax=v_max)
    ax2.set_title("After Histogram Equalization")
    ax2.axis('off')

    # fig.colorbar(im1, ax=axes.ravel().tolist())
    fig.colorbar(im1, ax=axes, fraction=0.046, pad=0.04)
    # fig.tight_layout()
    fig.savefig(output_path / "histogram_equalization_result.png")
    plt.close(fig)

    # ヒストグラムのプロット
    v_min = float(min(img_before.min(), img_after.min()))
    v_max = float(max(img_before.max(), img_after.max()))

    hist_before, bin_edges = np.histogram(
        img_before.flatten(), bins=256, range=(v_min, v_max)
    )
    hist_after, _ = np.histogram(
        img_after.flatten(), bins=256, range=(v_min, v_max)
    )
    
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_width = bin_edges[1] - bin_edges[0]

    ax.bar(bin_centers, hist_before,
        width=bin_width, alpha=0.5,
        label='Before Equalization (STD: {:.2f})'.format(np.std(img_before)))

    ax.bar(bin_centers, hist_after,
        width=bin_width, alpha=0.5,
        label='After Equalization (STD: {:.2f})'.format(np.std(img_after)))

    # ax.plot(hist_before, color='blue', label='Before Equalization (STD: {:.2f})'.format(np.std(img_before)))
    # ax.plot(hist_after, color='red', label='After Equalization (STD: {:.2f})'.format(np.std(img_after)))
    ax.set_title("Histograms Before and After Equalization")
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Frequency")  
    ax.legend(loc='upper right')
    fig.savefig(output_path / "histogram_equalization_result_Histograms.png")
    plt.close(fig)


def main(img_path: str) -> None:    
    # 画像読み込み
    img = load_image(Path(img_path))
    print(f"[INFO] Image shape: {img.shape}, dtype: {img.dtype}, min: {np.min(img)}, max: {np.max(img)}")
    if img.ndim == 3:
        print("[WARNING] This script is designed for single 2D images.")
        print("[INFO] Using only the middle slice.")
        if isinstance(img, list):
            img = img[len(img) // 2]
        else:
            img = img[img.shape[0] // 2, :, :]
        print(f"[INFO] New image shape: {img.shape}")

    # ヒストグラム平坦化の実行
    img_eq = global_histeq(img)

    # 画像と結果表示
    project_root = Path(__file__).resolve().parent.parent
    output_path = project_root / "output"

    save_before_after_images(img, img_eq, output_path)
    print(f"STD before: {np.std(img):.2f}")
    print(f"STD after : {np.std(img_eq):.2f}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("[ERROR] Usage: python global_histogram_equalization.py <path_to_dicom_or_folder>")
        sys.exit(1)
    
    img_path = Path(sys.argv[1])
    main(img_path)