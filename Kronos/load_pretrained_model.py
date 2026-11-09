import torch

from model import Kronos, KronosPredictor, KronosTokenizer


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
        model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
        predictor = KronosPredictor(
            model,
            tokenizer,
            device=str(device),
            max_context=512,
        )

        modules = {
            "model": predictor.model,
            "tokenizer": predictor.tokenizer,
        }
        misplaced_tensors = [
            f"{name}: {tensor.device}"
            for name, module in modules.items()
            for tensor in (*module.parameters(), *module.buffers())
            if tensor.device != device
        ]
        if misplaced_tensors:
            raise RuntimeError(
                f"Some model tensors are not on {device}: "
                + ", ".join(misplaced_tensors)
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)

    except (torch.cuda.OutOfMemoryError, MemoryError) as exc:
        print(f"Model loading failed due to insufficient memory on {device}: {exc}")
        raise

    print(
        f"Model and tokenizer loaded successfully on {device} "
        "with no memory errors."
    )
    return predictor


if __name__ == "__main__":
    main()
