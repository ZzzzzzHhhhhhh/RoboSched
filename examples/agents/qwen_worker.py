"""Frozen Qwen3-VL next-action example. No sampling or cross-session history."""
import base64
import hashlib
import io
import json
import os
import sys
from time import monotonic_ns


def main():
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, __version__

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Make exactly one assigned GPU visible")
    path = sys.argv[1]
    torch.set_num_threads(1)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path, dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager").eval().to("cuda")
    labels = [processor.tokenizer.encode(chr(65+i), add_special_tokens=False) for i in range(26)]
    if any(len(ids) != 1 for ids in labels):
        raise RuntimeError("Expected single token letters")
    ids = torch.tensor([item[0] for item in labels], device="cuda")
    print(json.dumps(dict(ready=True, model=model.config.model_type, torch=str(torch.__version__),
                          transformers=__version__, gpu=torch.cuda.get_device_name(0))), file=out)
    with torch.inference_mode():
        for data in sys.stdin.buffer:
            start = monotonic_ns()
            message = json.loads(data)
            n = message["count"]
            if type(n) is not int or not 1 <= n <= 26:
                raise ValueError("Invalid number of choices")
            pictures = [Image.open(io.BytesIO(base64.b64decode(raw, validate=True))).convert("RGB")
                        for raw in message["images"]]
            content = [{"type": "image"} for _ in pictures] + [dict(type="text", text=message["prompt"])]
            prompt = processor.apply_chat_template([dict(role="user", content=content)],
                                                    tokenize=False, add_generation_prompt=True)
            payload = processor(text=[prompt], images=pictures, return_tensors="pt")
            h = hashlib.sha256()
            for name, x in sorted(payload.items()):
                h.update(json.dumps([name, list(x.shape), str(x.dtype)]).encode())
                h.update(x.contiguous().view(torch.uint8).numpy().tobytes())
            batch = payload.to("cuda")
            logits = model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1]
            scores = logits.index_select(0, ids[:n]).float().cpu()
            if not bool(scores.isfinite().all()):
                raise ValueError("Non-finite label scores")
            result = dict(id=message["id"], choice=int(scores.argmax()), input=h.hexdigest(),
                          scores=hashlib.sha256(scores.numpy().tobytes()).hexdigest(),
                          tokens=int(batch.input_ids.size(-1)), service_ns=monotonic_ns()-start)
            print(json.dumps(result), file=out)


if __name__ == "__main__":
    main()
