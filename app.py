"""Interactive Streamlit UI for LDM-SR super-resolution & image restoration.

Launch with:
    streamlit run app.py
"""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
import torch
from PIL import Image, ImageDraw

from src.metrics import compute_pair_metrics
from src.model import LDMSRModel
from src.utils import (
    degrade_image,
    ensure_rgb,
    list_checkpoints,
    load_config,
    to_pil,
)

st.set_page_config(page_title="LDM-SR Restoration Tool", page_icon="🖼️", layout="wide")


@st.cache_resource(show_spinner="Loading pretrained LDM-SR pipeline ...")
def _load_model(
    model_id: str,
    checkpoint: str | None,
    device_pref: str,
    precision: str,
    enable_xformers: bool,
    attention_slicing: str,
) -> LDMSRModel:
    cfg = load_config()
    cfg["project"]["model_id"] = model_id
    cfg["project"]["device"] = device_pref
    cfg["project"]["precision"] = precision
    cfg["project"]["enable_xformers"] = enable_xformers
    cfg["project"]["attention_slicing"] = attention_slicing
    model = LDMSRModel.from_config(cfg)
    if checkpoint:
        model.load_finetune_checkpoint(checkpoint, merge=True)
    return model


def _split_comparison(before: Image.Image, after: Image.Image, ratio: float) -> Image.Image:
    """Interactive curtain view: left = before, right = after."""
    target = after.size
    left = before.resize(target, Image.Resampling.BICUBIC)
    canvas = left.copy()
    cut = int(target[0] * ratio)
    canvas.paste(after.crop((cut, 0, target[0], target[1])), (cut, 0))
    draw = ImageDraw.Draw(canvas)
    draw.line([(cut, 0), (cut, target[1])], fill=(255, 255, 255), width=3)
    return canvas


def main() -> None:
    cfg = load_config()
    app_cfg = cfg.get("app", {})
    steps_options = [int(s) for s in cfg.get("model", {}).get("ddim_steps", [20, 50, 100])]
    max_mb = float(app_cfg.get("max_upload_size_mb", 50))

    st.title("🖼️ Super-Resolution & Image Restoration (LDM-SR)")
    st.caption(
        "Latent Diffusion Super-Resolution — Rombach et al., CVPR 2022 · "
        "frozen f=4 VQ-VAE autoencoder + conditional denoising U-Net"
    )

    # ------------------------------------------------------------------ #
    # Sidebar controls
    # ------------------------------------------------------------------ #
    st.sidebar.header("Model & Sampling")
    model_choice = st.sidebar.radio("Model selection", ["Pretrained Baseline", "Fine-Tuned Checkpoint"])

    checkpoint: str | None = None
    if model_choice == "Fine-Tuned Checkpoint":
        available = list_checkpoints()
        labels = [str(p.relative_to(Path.cwd())) if str(p).startswith(str(Path.cwd())) else str(p) for p in available]
        choices = labels + ["Custom path..."]
        selected = st.sidebar.selectbox("Checkpoint", choices, index=0 if labels else 0)
        if selected == "Custom path...":
            checkpoint = st.sidebar.text_input("Checkpoint path", value="outputs/checkpoints/best")
        elif labels:
            checkpoint = str(available[choices.index(selected)])
        if not available:
            st.sidebar.info("No fine-tuned checkpoints found yet. Run `scripts/train_finetune.py` first.")
        elif checkpoint and not Path(checkpoint).exists():
            st.sidebar.warning(f"Checkpoint not found: {checkpoint}")

    steps = int(
        st.sidebar.select_slider(
            "DDIM Sampling Steps",
            options=steps_options,
            value=int(app_cfg.get("default_steps", 50)) if int(app_cfg.get("default_steps", 50)) in steps_options else steps_options[0],
        )
    )
    eta = st.sidebar.slider("DDIM eta (stochasticity)", 0.0, 1.0, float(cfg.get("model", {}).get("eta", 0.0)), 0.1)
    seed = st.sidebar.number_input("Random seed", min_value=0, max_value=2**31 - 1, value=int(cfg["project"].get("seed", 42)))

    st.sidebar.header("Degradation Simulator")
    simulate = st.sidebar.toggle("Simulate 4x degradation → restore", value=False)
    sim_mode = st.sidebar.selectbox("Degradation mode", ["bicubic", "bsr"], disabled=not simulate)
    view_mode = st.sidebar.radio("Comparison view", ["Side by side", "Interactive slider"])

    with st.sidebar.expander("Advanced (device / attention)"):
        device_pref = st.selectbox("Device", ["auto", "cuda", "mps", "cpu"], index=0)
        precision = st.selectbox("Precision", ["auto", "fp16", "bf16", "fp32"], index=0)
        enable_xformers = st.checkbox("xFormers attention", value=bool(cfg["project"].get("enable_xformers", False)))
        attention_slicing = st.selectbox("Attention slicing", ["auto", "on", "off"], index=0)

    # ------------------------------------------------------------------ #
    # Uploads
    # ------------------------------------------------------------------ #
    upload_label = (
        "Upload a clean/high-res image to degrade (PNG, JPG)"
        if simulate
        else "Upload a low-resolution or blurry image (PNG, JPG)"
    )
    uploaded = st.file_uploader(upload_label, type=["png", "jpg", "jpeg", "bmp", "webp"], key=f"input_{simulate}")
    gt_uploaded = st.file_uploader("Optional Ground Truth (HR) image for live metrics", type=["png", "jpg", "jpeg"], key="gt")

    if uploaded is not None and uploaded.size > max_mb * 1024 * 1024:
        st.error(f"Upload exceeds the {max_mb:.0f} MB limit.")
        st.stop()

    lr_image: Image.Image | None = None
    gt_image: Image.Image | None = None
    if uploaded is not None:
        try:
            raw = ensure_rgb(Image.open(io.BytesIO(uploaded.getvalue())))
            if simulate:
                # Align to multiple of 4 before degradation so LR -> HR is exact.
                w, h = (raw.width - raw.width % 4), (raw.height - raw.height % 4)
                clean = raw.crop((0, 0, max(4, w), max(4, h)))
                lr_image = degrade_image(
                    clean,
                    scale=int(cfg["data"]["dataset_a"].get("lr_scale", 4)),
                    mode=sim_mode,
                    degradation_cfg=cfg["data"]["degradation"],
                    seed=int(seed),
                )
                gt_image = clean
            else:
                lr_image = raw
        except Exception as exc:
            st.error(f"Could not read uploaded image: {exc}")
            st.stop()

    if gt_uploaded is not None:
        try:
            gt_image = ensure_rgb(Image.open(io.BytesIO(gt_uploaded.getvalue())))
        except Exception as exc:
            st.error(f"Could not read ground-truth image: {exc}")

    if lr_image is None:
        st.info("Upload an image to get started, or use the sidebar to choose a fine-tuned checkpoint and sampling steps.")
        return

    scale = int(cfg["data"]["dataset_a"].get("lr_scale", 4))
    st.write(f"**Input (LR):** {lr_image.width} × {lr_image.height} px  →  expected output ≈ {lr_image.width * scale} × {lr_image.height * scale} px")

    result_signature = (uploaded.file_id, simulate, sim_mode, steps, checkpoint, int(seed), float(eta))
    if st.button("🚀 Restore Image", type="primary"):
        try:
            with st.spinner("Loading model ..."):
                model = _load_model(
                    model_id=str(cfg["project"]["model_id"]),
                    checkpoint=checkpoint,
                    device_pref=device_pref,
                    precision=precision,
                    enable_xformers=enable_xformers,
                    attention_slicing="auto" if attention_slicing == "auto" else (attention_slicing == "on"),
                )
            generator = torch.Generator(device=model.device).manual_seed(int(seed))
            start = time.perf_counter()
            with st.spinner(f"Running DDIM sampling ({steps} steps) ..."):
                pred = to_pil(model.restore(lr_image, num_inference_steps=steps, eta=eta, generator=generator)[0])
            inference_time = time.perf_counter() - start

            st.session_state["pred"] = pred
            st.session_state["sig"] = result_signature
            st.session_state["time"] = inference_time
        except Exception as exc:
            st.error(f"Restoration failed: {exc}")
            with st.expander("Traceback"):
                import traceback

                st.code(traceback.format_exc())
            return

    pred = st.session_state.get("pred")
    if pred is None or st.session_state.get("sig") != result_signature:
        return
    inference_time = float(st.session_state["time"])

    # ------------------------------------------------------------------ #
    # Results: comparison view + optional live metrics
    # ------------------------------------------------------------------ #
    st.subheader("Before / After Comparison")

    if view_mode == "Interactive slider":
        split = st.slider("Drag to compare LR ↔ Restored", 0, 100, 50)
        st.image(_split_comparison(lr_image, pred, split / 100.0), width="stretch", caption="Left: LR / Before  ·  Right: Restored / After")
    else:
        cols = st.columns(2)
        cols[0].image(lr_image, caption="Before (LR / Degraded)", width="stretch")
        cols[1].image(pred, caption=f"After (LDM-SR · {steps} steps · {inference_time:.2f}s)", width="stretch")

    if gt_image is not None:
        st.subheader("Ground Truth & Live Metrics")
        gt_cols = st.columns(3)
        gt_cols[0].image(gt_image, caption="Ground Truth (HR)", width="stretch")
        gt_cols[1].image(pred, caption="Prediction", width="stretch")
        with st.spinner("Computing PSNR / SSIM / LPIPS ..."):
            scores = compute_pair_metrics(gt_image, pred, with_lpips=True, lpips_device="cpu")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("PSNR (dB) ↑", f"{scores['psnr']:.2f}")
        m2.metric("SSIM ↑", f"{scores['ssim']:.4f}")
        m3.metric("LPIPS ↓", f"{scores.get('lpips', float('nan')):.4f}")
        m4.metric("Inference Time", f"{inference_time:.2f} s")

    buf = io.BytesIO()
    pred.save(buf, format="PNG")
    st.download_button("⬇️ Download restored image (PNG)", data=buf.getvalue(), file_name="ldm_sr_restored.png", mime="image/png")


if __name__ == "__main__":
    main()
