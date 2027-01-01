"""CUDA version of the background compositing.

The frame is uploaded once and downloaded once. The matting model reads and
writes GPU memory directly, so nothing else crosses the bus at full size.
"""

from typing import Any, Callable, List

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    HAS_CUDA = torch.cuda.is_available()
except (ImportError, OSError):
    HAS_CUDA = False


def is_supported(session: Any) -> bool:
    return (HAS_CUDA and hasattr(session, "get_providers")
            and "CUDAExecutionProvider" in session.get_providers())


def blank(shape: tuple) -> "torch.Tensor":
    return torch.zeros(shape, device="cuda")


def _resize(image: "torch.Tensor", height: int, width: int) -> "torch.Tensor":
    if image.shape[2:] == (height, width):
        return image
    if image.shape[2] > height:
        return F.interpolate(image, (height, width), mode="area")
    return F.interpolate(image, (height, width), mode="bilinear", align_corners=False)


def _upload(frame: np.ndarray) -> "torch.Tensor":
    """BGR uint8 HWC on the CPU -> BGR float 0..1 NCHW on the GPU."""
    tensor = torch.from_numpy(np.ascontiguousarray(frame)).cuda()
    return tensor.permute(2, 0, 1)[None].float().div_(255.0)


def _download(image: "torch.Tensor") -> np.ndarray:
    pixels = image[0].permute(1, 2, 0).mul(255.0).round_().clamp_(0, 255)
    return pixels.to(torch.uint8).contiguous().cpu().numpy()


def infer(session: Any, rgb: "torch.Tensor", state: List[Any], ratio: np.ndarray):
    """Run the model on GPU memory. ``state`` holds numpy arrays or OrtValues."""
    rgb = rgb.contiguous()
    # ONNX Runtime uses its own CUDA stream: wait until the input is written.
    torch.cuda.synchronize()
    binding = session.io_binding()
    binding.bind_input("src", "cuda", 0, np.float32, tuple(rgb.shape), rgb.data_ptr())
    binding.bind_cpu_input("downsample_ratio", ratio)
    for i, tensor in enumerate(state, 1):
        if isinstance(tensor, np.ndarray):
            binding.bind_cpu_input(f"r{i}i", tensor)
        else:
            binding.bind_ortvalue_input(f"r{i}i", tensor)
    for output in session.get_outputs():
        binding.bind_output(output.name, "cuda", 0)
    session.run_with_iobinding(binding)
    foreground, alpha, *state = binding.get_outputs()
    return torch.from_dlpack(foreground), torch.from_dlpack(alpha), state


def composite(
    frame: np.ndarray,
    matting_size: tuple[int, int],
    run_matting: Callable,
    background: Any,
    blur_small: Callable,
    blur_size: tuple[int, int],
) -> np.ndarray:
    """``background`` is a BGR frame, a BGR colour, or None to blur the frame."""
    height, width = frame.shape[:2]
    with torch.inference_mode():
        image = _upload(frame)
        small = _resize(image, *matting_size)
        rgb = small.flip(1)
        thumb = F.interpolate(small, (18, 32), mode="area").mul(255.0)
        foreground, alpha = run_matting(rgb, thumb[0].permute(1, 2, 0).cpu().numpy())
        # Upscale only the colour correction, to keep the frame's full detail.
        # Not in place: ``small`` is ``image`` itself when the frame is small enough.
        clean = (image + _resize((foreground - rgb).flip(1), height, width)).clamp_(0, 1)
        full_alpha = _resize(alpha, height, width).clamp(0, 1)

        if background is None:
            tiny = _resize(small, *blur_size).mul(255.0)[0].permute(1, 2, 0).cpu().numpy()
            tiny_alpha = _resize(alpha, *blur_size).clamp(0, 1)[0, 0].cpu().numpy()
            blurred = _upload(blur_small(np.ascontiguousarray(tiny), tiny_alpha))
            background = _resize(blurred, height, width)
        elif isinstance(background, tuple):
            background = torch.tensor(background, device="cuda").view(1, 3, 1, 1) / 255.0
        else:
            background = _upload(background)
        return _download(torch.lerp(background.expand_as(clean), clean, full_alpha))
