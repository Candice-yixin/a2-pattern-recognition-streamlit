import math
from typing import Tuple

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw


st.set_page_config(page_title="模式识别与图像处理实验平台-图像滤波", layout="wide")


@st.cache_data
def load_image_from_bytes(data: bytes, max_side: int = 640) -> np.ndarray:
    img = Image.open(io_bytes(data)).convert("RGB")
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.BICUBIC)
    arr = np.asarray(img).astype(np.float32) / 255.0
    return arr


def io_bytes(data: bytes):
    import io

    return io.BytesIO(data)


def to_gray(img_rgb: np.ndarray) -> np.ndarray:
    return 0.299 * img_rgb[..., 0] + 0.587 * img_rgb[..., 1] + 0.114 * img_rgb[..., 2]


def normalize01(arr: np.ndarray) -> np.ndarray:
    arr_min = float(np.min(arr))
    arr_max = float(np.max(arr))
    if arr_max - arr_min < 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - arr_min) / (arr_max - arr_min)).astype(np.float32)


def to_uint8_image(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        img = np.clip(img, 0.0, 1.0)
        return (img * 255).astype(np.uint8)
    img = np.clip(img, 0.0, 1.0)
    return (img * 255).astype(np.uint8)


def ensure_odd(k: int) -> int:
    return k if k % 2 == 1 else k + 1


def gaussian_kernel(ksize: int, sigma: float) -> np.ndarray:
    radius = ksize // 2
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    kernel = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


def convolve2d(channel: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(channel, ((ph, ph), (pw, pw)), mode="reflect")
    out = np.zeros_like(channel, dtype=np.float32)
    h, w = channel.shape
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * padded[i : i + h, j : j + w]
    return out


def apply_kernel(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return convolve2d(img, kernel)
    channels = [convolve2d(img[..., c], kernel) for c in range(img.shape[2])]
    return np.stack(channels, axis=-1)


def median_filter(img: np.ndarray, ksize: int) -> np.ndarray:
    ksize = ensure_odd(ksize)
    pad = ksize // 2

    def _median_one(channel: np.ndarray) -> np.ndarray:
        padded = np.pad(channel, ((pad, pad), (pad, pad)), mode="reflect")
        sw = np.lib.stride_tricks.sliding_window_view(padded, (ksize, ksize))
        return np.median(sw, axis=(-2, -1)).astype(np.float32)

    if img.ndim == 2:
        return _median_one(img)
    channels = [_median_one(img[..., c]) for c in range(img.shape[2])]
    return np.stack(channels, axis=-1)


def sobel_gradients(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float32)
    gx = convolve2d(gray, kx)
    gy = convolve2d(gray, ky)
    mag = np.hypot(gx, gy).astype(np.float32)
    theta = np.arctan2(gy, gx).astype(np.float32)  # [-pi, pi]
    return gx, gy, mag, theta


def direction_to_rgb(theta: np.ndarray, magnitude: np.ndarray) -> np.ndarray:
    mag_n = normalize01(magnitude)
    r = 0.5 * (1.0 + np.cos(theta))
    g = 0.5 * (1.0 + np.cos(theta - 2 * math.pi / 3))
    b = 0.5 * (1.0 + np.cos(theta - 4 * math.pi / 3))
    rgb = np.stack([r, g, b], axis=-1)
    rgb = rgb * (0.25 + 0.75 * mag_n[..., None])
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def draw_roi_box(img_rgb: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    pil = Image.fromarray(to_uint8_image(img_rgb))
    draw = ImageDraw.Draw(pil)
    draw.rectangle([x, y, x + w, y + h], outline=(255, 80, 80), width=3)
    return np.asarray(pil).astype(np.float32) / 255.0


def fft_spectrum(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    mag = np.log1p(np.abs(fshift))
    return fshift, mag.astype(np.float32)


def build_frequency_mask(shape: Tuple[int, int], mode: str, cutoff: float) -> np.ndarray:
    h, w = shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    d = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    cutoff = max(cutoff, 1.0)

    if mode == "理想低通":
        mask = (d <= cutoff).astype(np.float32)
    elif mode == "理想高通":
        mask = (d >= cutoff).astype(np.float32)
    elif mode == "高斯低通":
        mask = np.exp(-(d * d) / (2 * cutoff * cutoff)).astype(np.float32)
    else:  # 高斯高通
        mask = (1.0 - np.exp(-(d * d) / (2 * cutoff * cutoff))).astype(np.float32)
    return mask


def ifft_reconstruct(fshift: np.ndarray) -> np.ndarray:
    ishift = np.fft.ifftshift(fshift)
    img_back = np.fft.ifft2(ishift)
    return np.real(img_back).astype(np.float32)


def translate_cyclic(gray: np.ndarray, tx: int, ty: int) -> np.ndarray:
    return np.roll(gray, shift=(ty, tx), axis=(0, 1)).astype(np.float32)


def rotate_image(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    pil = Image.fromarray(to_uint8_image(gray))
    out = pil.rotate(angle_deg, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
    return np.asarray(out).astype(np.float32) / 255.0


def scale_center(gray: np.ndarray, scale: float) -> np.ndarray:
    h, w = gray.shape
    pil = Image.fromarray(to_uint8_image(gray))
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))
    resized = pil.resize((nw, nh), Image.Resampling.BILINEAR)

    canvas = Image.new("L", (w, h), 0)
    if scale <= 1.0:
        ox = (w - nw) // 2
        oy = (h - nh) // 2
        canvas.paste(resized, (ox, oy))
        return np.asarray(canvas).astype(np.float32) / 255.0

    # scale > 1: 先放大，再中心裁剪
    rx, ry = nw // 2, nh // 2
    left = max(0, rx - w // 2)
    top = max(0, ry - h // 2)
    cropped = resized.crop((left, top, left + w, top + h))
    return np.asarray(cropped).astype(np.float32) / 255.0


def main():
    st.title("模式识别与图像处理 - 空间滤波")
    st.caption("包含：空间滤波比较 / 局部梯度方向演示 / 频域滤波与几何变换谱图比较")

    st.sidebar.header("输入设置")
    uploaded = st.sidebar.file_uploader(
        "上传图像（PNG/JPG/JPEG/BMP/TIFF）",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    )
    max_side = st.sidebar.slider("处理分辨率上限（长边）", 256, 1024, 640, 64)

    if not uploaded:
        st.info("请先在左侧上传一张图像。")
        return

    img_rgb = load_image_from_bytes(uploaded.getvalue(), max_side=max_side)
    img_gray = to_gray(img_rgb)
    h, w = img_gray.shape

    tab1, tab2, tab3 = st.tabs(
        ["1) 空间图像滤波器比较", "2) 局部区域梯度方向演示", "3) 频率域滤波与谱图变化"]
    )

    with tab1:
        st.subheader("常见空间滤波器（Box / Gaussian / Median / Sobel）")
        c1, c2 = st.columns([1, 1])
        with c1:
            ksize = ensure_odd(st.slider("核大小（Box/Gaussian）", 3, 15, 5, 2))
            sigma = st.slider("高斯 sigma", 0.3, 6.0, 1.2, 0.1)
        with c2:
            median_ksize = ensure_odd(st.slider("中值滤波核大小", 3, 9, 5, 2))
            selected = st.multiselect(
                "选择要比较的滤波器",
                ["Box", "Gaussian", "Median", "Sobel"],
                default=["Box", "Gaussian", "Median", "Sobel"],
            )

        if not selected:
            st.warning("请至少选择一个滤波器。")
        else:
            # 把原图放在第一列，与后续滤波结果等宽同排展示
            results = [("原图", img_rgb)]
            for f_name in selected:
                if f_name == "Box":
                    kernel = np.ones((ksize, ksize), dtype=np.float32) / float(ksize * ksize)
                    out = apply_kernel(img_rgb, kernel)
                    results.append((f"Box ({ksize}x{ksize})", out))
                elif f_name == "Gaussian":
                    kernel = gaussian_kernel(ksize, sigma)
                    out = apply_kernel(img_rgb, kernel)
                    results.append((f"Gaussian ({ksize}x{ksize}, sigma={sigma:.1f})", out))
                elif f_name == "Median":
                    out = median_filter(img_rgb, median_ksize)
                    results.append((f"Median ({median_ksize}x{median_ksize})", out))
                else:
                    gx, gy, mag, _ = sobel_gradients(img_gray)
                    sobel_img = np.stack([normalize01(mag)] * 3, axis=-1)
                    results.append(("Sobel 边缘幅值图", sobel_img))

            cols = st.columns(len(results))
            for idx, (name, result_img) in enumerate(results):
                with cols[idx]:
                    st.image(to_uint8_image(result_img), caption=name, use_container_width=True)

    with tab2:
        st.subheader("输入图像局部区域，计算并可视化该区域梯度方向")
        st.caption("实现步骤：Sobel 求导 -> 幅值/方向计算 -> 区域内主方向估计")

        x = st.slider("ROI 左上角 x", 0, max(0, w - 2), 0)
        y = st.slider("ROI 左上角 y", 0, max(0, h - 2), 0)
        roi_w = st.slider("ROI 宽度", 2, max(2, w - x), min(120, w - x))
        roi_h = st.slider("ROI 高度", 2, max(2, h - y), min(120, h - y))

        boxed = draw_roi_box(img_rgb, x, y, roi_w, roi_h)

        gx, gy, mag, theta = sobel_gradients(img_gray)
        roi_gx = gx[y : y + roi_h, x : x + roi_w]
        roi_gy = gy[y : y + roi_h, x : x + roi_w]
        roi_mag = mag[y : y + roi_h, x : x + roi_w]
        roi_theta = theta[y : y + roi_h, x : x + roi_w]

        weights = roi_mag + 1e-8
        cos_mean = float(np.sum(np.cos(roi_theta) * weights) / np.sum(weights))
        sin_mean = float(np.sum(np.sin(roi_theta) * weights) / np.sum(weights))
        dominant_deg = (math.degrees(math.atan2(sin_mean, cos_mean)) + 360.0) % 360.0

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("区域平均梯度幅值", f"{float(np.mean(roi_mag)):.4f}")
        col_b.metric("区域主梯度方向", f"{dominant_deg:.2f}°")
        col_c.metric("区域最大梯度幅值", f"{float(np.max(roi_mag)):.4f}")

        vis_mag = normalize01(roi_mag)
        vis_dir = direction_to_rgb(roi_theta, roi_mag)
        roi_gray = img_gray[y : y + roi_h, x : x + roi_w]

        # 与 tab1 一致：将相关图像放在同一排，统一缩小显示
        preview_items = [
            ("已框选局部区域", to_uint8_image(boxed)),
            ("ROI 灰度图", to_uint8_image(roi_gray)),
            ("ROI 梯度幅值", to_uint8_image(vis_mag)),
            ("ROI 梯度方向(颜色编码)", to_uint8_image(vis_dir)),
        ]
        preview_cols = st.columns(len(preview_items))
        for idx, (cap, arr) in enumerate(preview_items):
            preview_cols[idx].image(arr, caption=cap, use_container_width=True)

        hist, edges = np.histogram(
            np.degrees(roi_theta).ravel(),
            bins=18,
            range=(-180.0, 180.0),
            weights=roi_mag.ravel(),
        )
        st.write("方向直方图（按梯度幅值加权，区间为 -180°~180°）：")
        st.bar_chart(hist)
        st.caption(
            f"主方向估计采用向量平均法。角度分箱数={len(hist)}，每箱约 {(edges[1]-edges[0]):.1f}°。"
        )

    with tab3:
        st.subheader("频率域滤波（FFT/IFFT）与几何变换下谱图比较")

        st.markdown("**A. 频域滤波**")
        filter_mode = st.selectbox(
            "滤波器类型", ["理想低通", "理想高通", "高斯低通", "高斯高通"], index=2
        )
        max_r = int(math.sqrt((h // 2) ** 2 + (w // 2) ** 2))
        cutoff_max = max(4, max_r)
        cutoff_default = min(cutoff_max, max(2, max_r // 5))
        cutoff = st.slider("截止半径", 2, cutoff_max, cutoff_default)

        fshift, spec = fft_spectrum(img_gray)
        mask = build_frequency_mask((h, w), filter_mode, cutoff)
        filtered_shift = fshift * mask
        filtered_img = ifft_reconstruct(filtered_shift)
        filtered_spec = np.log1p(np.abs(filtered_shift)).astype(np.float32)

        # 与 tab1 一致：A 部分结果统一同排小图展示
        freq_items = [
            ("原图(灰度)", to_uint8_image(img_gray)),
            ("原图频谱(log)", to_uint8_image(normalize01(spec))),
            ("频域掩膜", to_uint8_image(normalize01(mask))),
            ("滤波后频谱(log)", to_uint8_image(normalize01(filtered_spec))),
            (f"IFFT 重建结果（{filter_mode}）", to_uint8_image(normalize01(filtered_img))),
        ]
        freq_cols = st.columns(len(freq_items))
        for idx, (cap, arr) in enumerate(freq_items):
            freq_cols[idx].image(arr, caption=cap, use_container_width=True)

        st.markdown("---")
        st.markdown("**B. 几何变换下的谱图变化（平移/旋转/缩放）**")
        t_type = st.radio("选择几何变换", ["平移", "旋转", "缩放"], horizontal=True)

        if t_type == "平移":
            tx = st.slider("平移 tx (像素)", -w // 3, w // 3, w // 8)
            ty = st.slider("平移 ty (像素)", -h // 3, h // 3, h // 8)
            transformed = translate_cyclic(img_gray, tx=tx, ty=ty)
            tip = "理论上：平移主要改变相位，幅度谱整体基本不变（循环平移时最明显）。"
        elif t_type == "旋转":
            angle = st.slider("旋转角度 (度)", -180, 180, 30)
            transformed = rotate_image(img_gray, angle)
            tip = "理论上：空间域旋转对应频谱按相同角度旋转。"
        else:
            scale = st.slider("缩放因子", 0.5, 2.0, 1.4, 0.05)
            transformed = scale_center(img_gray, scale)
            tip = "理论上：空间域放大对应频谱收缩，空间域缩小对应频谱扩张。"

        _, spec_o = fft_spectrum(img_gray)
        _, spec_t = fft_spectrum(transformed)

        # 与 tab1 一致：B 部分结果统一同排小图展示
        trans_items = [
            ("原图", to_uint8_image(img_gray)),
            (f"变换后图像（{t_type}）", to_uint8_image(transformed)),
            ("原图频谱(log)", to_uint8_image(normalize01(spec_o))),
            (f"变换后频谱(log)（{t_type}）", to_uint8_image(normalize01(spec_t))),
        ]
        trans_cols = st.columns(len(trans_items))
        for idx, (cap, arr) in enumerate(trans_items):
            trans_cols[idx].image(arr, caption=cap, use_container_width=True)

        # 频谱相似度（仅用于直观比较）
        corr = float(
            np.nan_to_num(
                np.corrcoef(normalize01(spec_o).ravel(), normalize01(spec_t).ravel())[0, 1],
                nan=0.0,
            )
        )
        st.metric("原图与变换后频谱相关系数", f"{corr:.4f}")
        st.caption(tip)


if __name__ == "__main__":
    main()
