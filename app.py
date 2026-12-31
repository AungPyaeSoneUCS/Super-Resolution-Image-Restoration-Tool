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

st.set_page_config(page_title="LDM-SR Image Restoration", page_icon=":material/auto_awesome:", layout="wide")


@st.cache_resource(show_spinner=False)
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


def _resize_to_scale(image: Image.Image, scale_factor: int) -> Image.Image:
    """Resize the pretrained model's 4x result to the selected output scale."""
    target_size = (image.width // 4 * scale_factor, image.height // 4 * scale_factor)
    if image.size == target_size:
        return image
    return image.resize(target_size, Image.Resampling.LANCZOS)


def _format_file_size(size_bytes: int) -> str:
    """Format an image size for the input and output detail panels."""
    size = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{int(size)} B" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} GB"


def _image_to_png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _render_workflow_steps(states: tuple[str, str, str], sampling_steps: int) -> None:
    step_details = (
        (
            "Add your image",
            "Input image checked and ready.",
            "Upload one photo to get started.",
            "The uploaded image could not be validated. Choose another image and try again.",
        ),
        (
            "Load the restoration model",
            "Loading the restoration model. Weights download on first use if needed.",
            "Ready to load the restoration model. First-use weights may need to download.",
            "Model loading failed. Check your connection or model cache, then retry.",
        ),
        (
            "Restore and save",
            f"Restoring image ({sampling_steps} DDIM steps).",
            "Waiting for the restoration model to load.",
            "Restoration failed. Review the error below and retry.",
        ),
    )
    status_details = {
        "complete": ("Complete", "green", ":material/check_circle:"),
        "active": ("In progress", "blue", ":material/pending:"),
        "ready": ("Ready", "blue", ":material/play_circle:"),
        "waiting": ("Waiting", "gray", ":material/schedule:"),
        "error": ("Error", "red", ":material/error:"),
    }
    columns = st.columns(3)
    for index, (column, state, (title, active_description, waiting_description, error_description)) in enumerate(
        zip(columns, states, step_details), start=1
    ):
        label, color, icon = status_details[state]
        description = {
            "active": active_description,
            "ready": waiting_description,
            "waiting": "This step starts when the previous step is complete.",
            "complete": (
                "Input image checked and ready."
                if index == 1
                else "Restoration model loaded and ready."
                if index == 2
                else "Restored image is ready to compare and download."
            ),
            "error": error_description,
        }[state]
        workflow_key = f"workflow_step_{index}_{''.join(states)}"
        with column.container(border=True, key=workflow_key):
            st.badge(f"Step {index} of 3 · {label}", icon=icon, color=color)
            st.markdown(f"**{title}**")
            st.caption(description)
            if state == "waiting":
                st.html(f"<style>.st-key-{workflow_key} {{ opacity: 0.55; }}</style>")


def main() -> None:
    cfg = load_config()
    app_cfg = cfg.get("app", {})
    steps_options = [int(step) for step in cfg.get("model", {}).get("ddim_steps", [20, 50, 100])]
    steps_options = [step for step in steps_options if 1 <= step <= 1000] or [20, 50, 100]
    configured_default_steps = int(app_cfg.get("default_steps", 50))
    default_steps = configured_default_steps if 1 <= configured_default_steps <= 1000 else steps_options[0]
    max_mb = float(app_cfg.get("max_upload_size_mb", 50))

    st.title("Super-resolution image restoration", icon=":material/auto_awesome:")
    st.caption(
        "Bring a low-resolution or blurry photo into focus, compare the result, and save a restored PNG."
    )

    # ------------------------------------------------------------------ #
    # Sidebar controls
    # ------------------------------------------------------------------ #
    with st.sidebar.container(border=True):
        st.subheader("Model and sampling", icon=":material/tune:")
        model_options = {"Pretrained": "Pretrained Baseline", "Fine-tuned": "Fine-Tuned Checkpoint"}
        selected_model = st.segmented_control(
            "Model selection",
            options=list(model_options),
            default="Pretrained",
            key="model_selection",
            width="stretch",
        )
        model_choice = model_options.get(selected_model or "Pretrained", "Pretrained Baseline")

        checkpoint: str | None = None
        if model_choice == "Fine-Tuned Checkpoint":
            available = list_checkpoints()
            labels = [str(p.relative_to(Path.cwd())) if str(p).startswith(str(Path.cwd())) else str(p) for p in available]
            choices = labels + ["Custom path..."]
            selected = st.selectbox("Checkpoint", choices, index=0 if labels else 0)
            if selected == "Custom path...":
                checkpoint = st.text_input("Checkpoint path", value="outputs/checkpoints/best")
            elif labels:
                checkpoint = str(available[choices.index(selected)])
            if not available:
                st.info("No fine-tuned checkpoints found yet. Run `scripts/train_finetune.py` first.")
            elif checkpoint and not Path(checkpoint).exists():
                st.warning(f"Checkpoint not found: {checkpoint}")

        step_choice = st.segmented_control(
            "DDIM sampling steps",
            options=[*(str(step) for step in steps_options), "Custom"],
            default=str(default_steps) if default_steps in steps_options else "Custom",
            key="ddim_steps_choice",
            width="stretch",
        )
        if step_choice == "Custom":
            steps = int(
                st.number_input(
                    "Custom step count",
                    min_value=1,
                    max_value=1000,
                    value=default_steps,
                    step=1,
                    key="custom_ddim_steps",
                )
            )
            st.caption("Choose 1–1,000 steps. More steps take longer.")
        else:
            steps = int(step_choice or steps_options[0])

        eta = st.slider("DDIM eta (stochasticity)", 0.0, 1.0, float(cfg.get("model", {}).get("eta", 0.0)), 0.1)
        seed = st.number_input("Random seed", min_value=0, max_value=2**31 - 1, value=int(cfg["project"].get("seed", 42)))
        scale_options = [2, 4, 6, 8, 16]
        configured_scale = int(cfg["data"]["dataset_a"].get("lr_scale", 4))
        default_scale = configured_scale if configured_scale in scale_options else 4
        selected_scale = st.segmented_control(
            "Output scale factor (f)",
            options=[f"f={factor}" for factor in scale_options],
            default=f"f={default_scale}",
            key="output_scale_factor",
            width="stretch",
        )
        scale_factor = int((selected_scale or f"f={default_scale}").split("=", 1)[1])
        st.caption("The pretrained model is native f=4; other factors resize its 4× output.")

    with st.sidebar.container(border=True):
        st.subheader("Degradation and comparison", icon=":material/compare:")
        simulate = st.toggle("Simulate degradation → restore", value=False)
        sim_mode = st.segmented_control(
            "Degradation mode",
            ["bicubic", "bsr"],
            default="bicubic",
            disabled=not simulate,
            key="degradation_mode",
            width="stretch",
        )
        view_mode = st.segmented_control(
            "Comparison view",
            ["Side by side", "Interactive slider"],
            default="Side by side",
            key="comparison_view",
            width="stretch",
        )

    with st.sidebar.expander("Advanced settings", icon=":material/settings:"):
        device_pref = st.selectbox("Device", ["auto", "cuda", "mps", "cpu"], index=0)
        precision = st.selectbox("Precision", ["auto", "fp16", "bf16", "fp32"], index=0)
        enable_xformers = st.checkbox("xFormers attention", value=bool(cfg["project"].get("enable_xformers", False)))
        attention_slicing = st.selectbox("Attention slicing", ["auto", "on", "off"], index=0)

    # ------------------------------------------------------------------ #
    # Uploads
    # ------------------------------------------------------------------ #
    upload_label = (
        "Choose one clean/high-resolution image to degrade"
        if simulate
        else "Choose one low-resolution or blurry image"
    )
    with st.container(border=True):
        st.subheader("1. Add your image")
        uploaded = st.file_uploader(
            upload_label,
            type=["png", "jpg", "jpeg", "bmp", "webp"],
            accept_multiple_files=False,
            key=f"input_{simulate}",
        )
        with st.expander("Optional ground-truth image for quality metrics", icon=":material/analytics:"):
            gt_uploaded = st.file_uploader("Ground-truth image (PNG or JPG)", type=["png", "jpg", "jpeg"], key="gt")

    if uploaded is not None and uploaded.size > max_mb * 1024 * 1024:
        _render_workflow_steps(("error", "waiting", "waiting"), steps)
        st.error(f"Upload exceeds the {max_mb:.0f} MB limit.")
        st.stop()
    if gt_uploaded is not None and gt_uploaded.size > max_mb * 1024 * 1024:
        st.error(f"Ground-truth image exceeds the {max_mb:.0f} MB limit.")
        st.stop()

    lr_image: Image.Image | None = None
    gt_image: Image.Image | None = None
    if uploaded is not None:
        try:
            raw = ensure_rgb(Image.open(io.BytesIO(uploaded.getvalue())))
            uploaded_dimensions = raw.size
            if simulate:
                # Align to the selected scale so LR -> HR dimensions are exact.
                w = raw.width - raw.width % scale_factor
                h = raw.height - raw.height % scale_factor
                if w == 0 or h == 0:
                    raise ValueError(f"Image must be at least {scale_factor} pixels wide and high.")
                clean = raw.crop((0, 0, w, h))
                lr_image = degrade_image(
                    clean,
                    scale=scale_factor,
                    mode=sim_mode,
                    degradation_cfg=cfg["data"]["degradation"],
                    seed=int(seed),
                )
                gt_image = clean
            else:
                lr_image = raw
        except Exception as exc:
            _render_workflow_steps(("error", "waiting", "waiting"), steps)
            st.error(f"Could not read uploaded image: {exc}")
            st.stop()

    if gt_uploaded is not None:
        try:
            gt_image = ensure_rgb(Image.open(io.BytesIO(gt_uploaded.getvalue())))
        except Exception as exc:
            st.error(f"Could not read ground-truth image: {exc}")

    if lr_image is None:
        _render_workflow_steps(("active", "waiting", "waiting"), steps)
        st.info("Drop an image above or choose a file to begin. One image is processed at a time.")
        return

    st.subheader("Original image")
    preview_column, details_column = st.columns([1.5, 1], vertical_alignment="top")
    preview_column.image(
        raw,
        caption="Uploaded source photo",
        width="stretch",
        alt="Uploaded source photo before optional degradation for restoration.",
    )
    with details_column.container(border=True):
        details_left, details_right = st.columns(2)
        details_left.metric("File name", Path(uploaded.name).name)
        details_left.metric("Format", (uploaded.type or Path(uploaded.name).suffix.lstrip(".") or "Unknown").split("/")[-1].upper())
        details_right.metric("File size", _format_file_size(uploaded.size))
        details_left.metric("Uploaded dimensions", f"{uploaded_dimensions[0]} × {uploaded_dimensions[1]} px")
        details_right.metric("Model input dimensions", f"{lr_image.width} × {lr_image.height} px")

    st.caption(
        f"Expected output: {lr_image.width * scale_factor} × {lr_image.height * scale_factor} px "
        f"at f={scale_factor}."
    )

    result_signature = (
        uploaded.file_id,
        simulate,
        sim_mode,
        scale_factor,
        steps,
        checkpoint,
        str(cfg["project"]["model_id"]),
        device_pref,
        precision,
        enable_xformers,
        attention_slicing,
        int(seed),
        float(eta),
    )
    existing_pred = st.session_state.get("pred")
    result_ready = existing_pred is not None and st.session_state.get("sig") == result_signature
    workflow_steps = st.empty()
    with workflow_steps.container():
        states = ("complete", "complete", "complete") if result_ready else ("complete", "ready", "waiting")
        _render_workflow_steps(states, steps)

    st.subheader("2. Restore image")
    st.caption("The first run may download model weights. Later runs reuse the cached model.")
    if st.button("Restore image", icon=":material/auto_awesome:", type="primary", width="stretch", key="restore_image"):
        st.session_state.pop("pred", None)
        active_step = 2
        with workflow_steps.container():
            _render_workflow_steps(("complete", "active", "waiting"), steps)
        processing_status = st.status("Step 2 of 3 · loading the restoration model", expanded=True)
        try:
            with processing_status:
                st.write("Step 1 of 3 · Input image checked and ready.")
                st.write("Step 2 of 3 · Loading the restoration model. Weights download on first use if needed.")
                model = _load_model(
                    model_id=str(cfg["project"]["model_id"]),
                    checkpoint=checkpoint,
                    device_pref=device_pref,
                    precision=precision,
                    enable_xformers=enable_xformers,
                    attention_slicing="auto" if attention_slicing == "auto" else (attention_slicing == "on"),
                )
                active_step = 3
                with workflow_steps.container():
                    _render_workflow_steps(("complete", "complete", "active"), steps)
                processing_status.update(label=f"Step 3 of 3 · restoring image ({steps} DDIM steps)", state="running")
                st.write(f"Step 3 of 3 · Restoring image with {steps} DDIM sampling steps.")
                generator = torch.Generator(device=model.device).manual_seed(int(seed))
                start = time.perf_counter()
                pred = to_pil(model.restore(lr_image, num_inference_steps=steps, eta=eta, generator=generator)[0])
                pred = _resize_to_scale(pred, scale_factor)
                inference_time = time.perf_counter() - start

                processing_status.update(label="Restoration complete", state="complete", expanded=False)
                st.session_state["pred"] = pred
                st.session_state["sig"] = result_signature
                st.session_state["time"] = inference_time
                with workflow_steps.container():
                    _render_workflow_steps(("complete", "complete", "complete"), steps)
        except Exception as exc:
            processing_status.update(label=f"Step {active_step} of 3 failed", state="error", expanded=True)
            failed_states = tuple("complete" if index < active_step else "error" if index == active_step else "waiting" for index in range(1, 4))
            with workflow_steps.container():
                _render_workflow_steps(failed_states, steps)
            st.error(f"Step {active_step} of 3 failed: {exc}", icon=":material/error:")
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
    st.subheader("3. Compare and download")
    output_bytes = _image_to_png_bytes(pred)
    output_file_name = "ldm_sr_restored.png"
    result_columns = st.columns(2)
    with result_columns[0].container(border=True):
        st.subheader("Original image")
        st.image(
            lr_image,
            caption="Input to LDM-SR",
            width="stretch",
            alt="Uploaded low-resolution or degraded image used as model input.",
        )
        st.metric("Input dimensions", f"{lr_image.width} × {lr_image.height} px")
        st.metric("Input file size", _format_file_size(uploaded.size))
    with result_columns[1].container(border=True):
        st.subheader("Restored output")
        st.image(
            pred,
            caption=f"LDM-SR · {steps} steps · {inference_time:.2f} s",
            width="stretch",
            alt=f"Model-restored image at f={scale_factor} output scale.",
        )
        st.metric("Output file name", output_file_name)
        st.metric("Output dimensions", f"{pred.width} × {pred.height} px")
        st.metric("Output format", "PNG")
        st.metric("Output file size", _format_file_size(len(output_bytes)))
        st.download_button(
            "Download restored image (PNG)",
            data=output_bytes,
            file_name=output_file_name,
            mime="image/png",
            icon=":material/download:",
            on_click="ignore",
            width="stretch",
            key="download_restored_image",
        )

    if view_mode == "Interactive slider":
        st.subheader("Interactive comparison")
        split = st.slider("Compare input and restored image", 0, 100, 50)
        st.image(
            _split_comparison(lr_image, pred, split / 100.0),
            width="stretch",
            caption="Move the divider to compare the input on the left with the restored output on the right.",
            alt="Interactive split view of the input photo and restored output.",
        )

    if gt_image is not None:
        st.subheader("Ground truth and quality metrics")
        gt_cols = st.columns(2)
        gt_cols[0].image(
            gt_image,
            caption="Ground Truth (HR)",
            width="stretch",
            alt="High-resolution reference image used to calculate quality metrics.",
        )
        gt_cols[1].image(
            pred,
            caption="Prediction",
            width="stretch",
            alt="Restored prediction compared with the high-resolution reference.",
        )
        with st.status("Computing PSNR / SSIM / LPIPS ...", expanded=True) as metrics_status:
            scores = compute_pair_metrics(gt_image, pred, with_lpips=True, lpips_device="cpu")
            metrics_status.update(label="Quality metrics complete", state="complete", expanded=False)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("PSNR (dB) ↑", f"{scores['psnr']:.2f}")
        m2.metric("SSIM ↑", f"{scores['ssim']:.4f}")
        m3.metric("LPIPS ↓", f"{scores.get('lpips', float('nan')):.4f}")
        m4.metric("Inference Time", f"{inference_time:.2f} s")


if __name__ == "__main__":
    main()
