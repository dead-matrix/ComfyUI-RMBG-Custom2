from typing import Dict, Tuple, Optional, Iterable

import cv2
import numpy as np
from PIL import Image
from rembg import new_session, remove

try:
    import torch
except Exception:
    torch = None


# ----------------------- helpers -----------------------

def _to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _as_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    raise TypeError(f"Unsupported array type: {type(x)}")


def _image_tensor_to_pil(t) -> Image.Image:
    arr = _as_numpy(t)
    if arr.ndim != 4 or arr.shape[-1] not in (1, 3, 4):
        raise ValueError("IMAGE must be [B,H,W,C] with C in {1,3,4}")
    arr = np.clip(arr[0], 0.0, 1.0)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]
    return Image.fromarray(_to_uint8(arr * 255.0), mode="RGB")


def _pil_to_image_tensor(img: Image.Image):
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return arr[None, ...]


def _mask_to_tensor(mask) -> np.ndarray:
    m = _as_numpy(mask)
    if m.ndim == 3 and m.shape[-1] == 3:
        m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    if m.ndim == 2:
        m = m[None, ...]
    m = m.astype(np.float32)
    if m.max() > 1.0:
        m = m / 255.0
    return m


def _ensure_size(img: Image.Image, size: Tuple[int, int]) -> Image.Image:
    return img if img.size == size else img.resize(size, Image.LANCZOS)


def _pick_providers() -> Iterable[str]:
    return ["CUDAExecutionProvider", "CPUExecutionProvider"]


def _select_model(rembg_model: str) -> str:
    table = {
        "RMBG-2.0": "isnet-general-use",
        "ISNet-General": "isnet-general-use",
    }
    return table.get(rembg_model, "isnet-general-use")


def _pad_to_multiple(img: Image.Image, mult: int) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    w, h = img.size
    tw = (w + mult - 1) // mult * mult
    th = (h + mult - 1) // mult * mult
    if (tw, th) == (w, h):
        return img, (0, 0, 0, 0)
    pad_l = (tw - w) // 2
    pad_r = tw - w - pad_l
    pad_t = (th - h) // 2
    pad_b = th - h - pad_t
    padded = Image.new("RGB", (tw, th), (0, 0, 0))
    padded.paste(img, (pad_l, pad_t))
    return padded, (pad_l, pad_t, pad_r, pad_b)


def _unpad(arr: np.ndarray, pads: Tuple[int, int, int, int]) -> np.ndarray:
    l, t, r, b = pads
    h, w = arr.shape[:2]
    return arr[t: h - b if b else h, l: w - r if r else w]


def _apply_sensitivity(alpha_u8: np.ndarray, sensitivity: float) -> np.ndarray:
    if sensitivity == 1.0:
        return alpha_u8
    a = np.clip(alpha_u8.astype(np.float32) / 255.0 * float(sensitivity), 0.0, 1.0)
    return _to_uint8(a * 255.0)


def _offset_mask(mask_u8: np.ndarray, offset_px: int) -> np.ndarray:
    if offset_px == 0:
        return mask_u8
    k = abs(int(offset_px))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k * 2 + 1, k * 2 + 1))
    return cv2.dilate(mask_u8, kernel, 1) if offset_px > 0 else cv2.erode(mask_u8, kernel, 1)


def _blur_mask(mask_u8: np.ndarray, blur_px: int) -> np.ndarray:
    if blur_px <= 0:
        return mask_u8
    k = int(blur_px) * 2 + 1
    return cv2.GaussianBlur(mask_u8, (k, k), 0)


def _refine_foreground(rgb_u8: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    if not np.any(mask_u8):
        return np.zeros_like(rgb_u8)
    a = (mask_u8.astype(np.float32) / 255.0)[..., None]
    return _to_uint8(rgb_u8.astype(np.float32) * a)


def _tensor_image_to_u8(img_tensor) -> np.ndarray:
    arr = _as_numpy(img_tensor)
    arr = np.clip(arr[0], 0.0, 1.0)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=2)
    return _to_uint8(arr * 255.0)


def _composite(fg_rgb_u8: np.ndarray, mask_u8: np.ndarray, bg_mode: str, bg_image: Optional[np.ndarray]):
    if bg_mode == "Alpha":
        rgba = np.concatenate([fg_rgb_u8, mask_u8[..., None]], axis=2)
        return rgba, mask_u8
    if bg_mode == "Black":
        bg = np.zeros_like(fg_rgb_u8)
    elif bg_mode == "White":
        bg = np.full_like(fg_rgb_u8, 255)
    elif bg_mode == "Image" and bg_image is not None:
        bg = bg_image
        if bg.shape[:2] != fg_rgb_u8.shape[:2]:
            bg = cv2.resize(bg, (fg_rgb_u8.shape[1], fg_rgb_u8.shape[0]), interpolation=cv2.INTER_CUBIC)
    else:
        bg = np.zeros_like(fg_rgb_u8)
    a = (mask_u8.astype(np.float32) / 255.0)[..., None]
    comp = _to_uint8(fg_rgb_u8.astype(np.float32) * a + bg.astype(np.float32) * (1.0 - a))
    return comp, mask_u8


# ----------------------- node -----------------------

class RMBG_Custom2:
    @classmethod
    def INPUT_TYPES(cls) -> Dict:
        return {
            "required": {"image": ("IMAGE",)},
            "optional": {
                "background_image": ("IMAGE",),
                "model": (["RMBG-2.0", "ISNet-General"], {"default": "RMBG-2.0"}),
                "sensitivity": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 3.0, "step": 0.01}),
                "processing_resolution": (["512", "768", "1024", "1536", "2048"], {"default": "1024"}),
                "mask_blur": ("INT", {"default": 0, "min": 0, "max": 128, "step": 1}),
                "mask_offset": ("INT", {"default": 0, "min": -128, "max": 128, "step": 1}),
                "invert_output": ("BOOLEAN", {"default": False}),
                "refine_foreground": ("BOOLEAN", {"default": False}),
                "background_mode": (["Alpha", "Black", "White", "Image"], {"default": "Alpha"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "mask", "debug")
    FUNCTION = "run"
    CATEGORY = "image/rmbg"

    _session_cache = {}

    def _get_session(self, model_name: str):
        key = model_name
        if key not in self._session_cache:
            self._session_cache[key] = new_session(model_name=model_name,
                                                   providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        return self._session_cache[key]

    def run(
            self,
            image,
            background_image=None,
            model="RMBG-2.0",
            sensitivity=1.0,
            processing_resolution="1024",
            mask_blur=0,
            mask_offset=0,
            invert_output=False,
            refine_foreground=False,
            background_mode="Alpha",
    ):
        pil = _image_tensor_to_pil(image)
        pil, pads = _pad_to_multiple(pil, 32)

        session = self._get_session(_select_model(model))

        target = int(processing_resolution)
        pil_in = _ensure_size(pil, (target, target)) if pil.width != pil.height else pil.resize((target, target),
                                                                                                Image.LANCZOS)
        out = remove(pil_in, session=session)
        out_np = np.array(out)  # RGBA

        if out_np.shape[-1] == 4:
            alpha = out_np[..., 3]
            rgb_padded = np.array(pil_in.convert("RGB"))
        else:
            alpha = np.full(out_np.shape[:2], 255, np.uint8)
            rgb_padded = out_np[..., :3]

        alpha = _apply_sensitivity(alpha, sensitivity)
        if mask_offset:
            alpha = _offset_mask(alpha, mask_offset)
        if mask_blur:
            alpha = _blur_mask(alpha, mask_blur)
        if invert_output:
            alpha = 255 - alpha

        # вернуть к исходному размеру
        rgb_full = np.array(pil.convert("RGB"))
        alpha = cv2.resize(alpha, (rgb_full.shape[1], rgb_full.shape[0]), interpolation=cv2.INTER_LINEAR)

        if refine_foreground:
            rgb_full = _refine_foreground(rgb_full, alpha)

        bg_img = None
        if background_mode == "Image" and background_image is not None:
            bg_img = _tensor_image_to_u8(background_image)

        comp, mask_u8 = _composite(rgb_full, alpha, background_mode, bg_img)

        result_img = _pil_to_image_tensor(
            Image.fromarray(comp if comp.ndim == 3 and comp.shape[2] == 3 else comp[..., :3]))
        mask_tensor = _mask_to_tensor(mask_u8)

        return result_img, mask_tensor, "providers=CUDA"


NODE_CLASS_MAPPINGS = {"RMBG_Custom2": RMBG_Custom2}
NODE_DISPLAY_NAME_MAPPINGS = {"RMBG_Custom2": "RMBG Custom 2"}
