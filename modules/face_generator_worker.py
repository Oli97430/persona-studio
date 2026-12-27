"""Draws fictional portraits, in a process of its own.

Run by ``modules.face_generator`` with any Python that has diffusers; it must
not import anything from this project. It reads one JSON request per line on
stdin and answers with one JSON object per line on stdout. Only models already
in the Hugging Face cache are used: nothing is downloaded.
"""

import sys

# This folder holds a typing.py that would hide the standard one.
sys.path.pop(0)

import json  # noqa: E402
import os  # noqa: E402

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

BASE_MODEL = "RunDiffusion/Juggernaut-XL-v9"
VAE_MODEL = "madebyollin/sdxl-vae-fp16-fix"
SIZE = 832
# A distilled model would take 5 steps, but draws nearly the same person every time.
STEPS = 12
GUIDANCE = 4.0
# Random change of the description, as a share of its spread: the pictures of a
# batch are then clearly different people. Higher, the description is less followed.
VARIATION = 0.3


def load():
    import torch
    from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusionXLPipeline

    vae = AutoencoderKL.from_pretrained(VAE_MODEL, torch_dtype=torch.float16)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        BASE_MODEL, vae=vae, torch_dtype=torch.float16, variant="fp16",
        add_watermarker=False,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, use_karras_sigmas=True)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to("cuda")


def draw(pipe, prompt: str, avoid: str, seed: int):
    import torch

    generator = torch.Generator("cuda").manual_seed(seed)
    words, avoid_words, summary, avoid_summary = pipe.encode_prompt(
        prompt, negative_prompt=avoid, device="cuda")
    words = words + VARIATION * words.std() * torch.randn(
        words.shape, generator=generator, device="cuda", dtype=words.dtype)
    return pipe(
        prompt_embeds=words, negative_prompt_embeds=avoid_words,
        pooled_prompt_embeds=summary, negative_pooled_prompt_embeds=avoid_summary,
        width=SIZE, height=SIZE, num_inference_steps=STEPS, guidance_scale=GUIDANCE,
        generator=generator,
    ).images[0]


def main() -> None:
    # Libraries print on stdout too: keep the real one for the answers.
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def answer(**fields) -> None:
        answers.write(json.dumps(fields) + "\n")
        answers.flush()

    try:
        pipe = load()
    except Exception as error:
        answer(event="error", message=f"{type(error).__name__}: {error}")
        return
    answer(event="ready")

    for line in sys.stdin:
        request = json.loads(line)
        try:
            for path, *description in zip(
                    request["paths"], request["prompts"], request["avoid"], request["seeds"]):
                draw(pipe, *description).save(path)
                answer(event="image", id=request["id"], path=path)
            answer(event="done", id=request["id"])
        except Exception as error:
            answer(event="error", id=request["id"],
                   message=f"{type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
