import logging
import onnx
import torch

logger = logging.getLogger("facenn")


def export_to_onnx(model, output_path, input_shape=(1, 3, 112, 112), opset_version=12) -> bool:
    """
    Export a PyTorch model to ONNX format.
    Preserves the model's original device after export.
    """
    orig_device = None
    try:
        orig_device = next(model.parameters()).device
    except StopIteration:
        pass

    model.eval()
    model.to("cpu")  # Export on CPU to avoid device-specific ops in graph

    dummy_input = torch.randn(*input_shape, device="cpu")

    try:
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        )
        logger.info("Successfully exported model to %s", output_path)

        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        logger.info("ONNX model verified: %s", output_path)
        return True
    except Exception as exc:
        logger.error("ONNX export failed for %s: %s", output_path, exc)
        return False
    finally:
        if orig_device is not None and orig_device.type != "cpu":
            model.to(orig_device)
