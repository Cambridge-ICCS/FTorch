"""Module containing validation functions for pt2ts input and output files."""

import os
import sys
import warnings

import torch

__all__ = [
    "validate_file_exists",
    "validate_input_model_file",
    "validate_input_tensor_file",
    "validate_output_model_file",
    "validate_output_tensors",
    "validate_model_device_types",
    "validate_model_device_indices",
    "validate_device_types",
    "validate_device_indices",
]


def _first_parameter(model):
    """Return the first parameter of a model, or None if it has no parameters.

    Models without parameters include parameter-free models and frozen TorchScript
    models (as produced by tracing in pt2ts), whose weights are stored as constants.

    Parameters
    ----------
    model : torch.nn.Module
        The model to inspect.
    """
    return next(iter(model.parameters()), None)


def validate_file_exists(filename, description):
    """Check a file exists.

    Parameters
    ----------
    filename : str
        Name of the file
    description : str
        Brief description of the file contents
    """
    if not os.path.exists(filename):
        input_file_error = f"{description} file '{filename}' cannot be found."
        raise FileNotFoundError(input_file_error)


def validate_input_model_file(input_model_file):
    """Check the input model file exists and has the correct extension.

    Parameters
    ----------
    input_model_file : str
        Name of the input model file
    """
    input_model_root, input_model_ext = os.path.splitext(input_model_file)
    if input_model_ext != ".pt":
        value_error = (
            f"PyTorch input model file '{input_model_file}' has extension"
            f" {input_model_ext} but .pt was expected."
        )
        raise ValueError(value_error)
    validate_file_exists(input_model_file, "PyTorch input model")


def validate_input_tensor_file(input_tensor_file):
    """Check the input tensor file exists and has the correct extension.

    Parameters
    ----------
    input_tensor_file : str
        Name of the input model file
    """
    _, input_tensor_ext = os.path.splitext(input_tensor_file)
    if input_tensor_ext != ".pt":
        value_error = (
            f"PyTorch input tensor file '{input_tensor_file}' has extension"
            f" {input_tensor_ext} but .pt was expected."
        )
        raise ValueError(value_error)
    validate_file_exists(input_tensor_file, "PyTorch input tensor")


def validate_output_model_file(output_model_file, input_model_file):
    """Check the output model file has the correct file extension.

    Also raise a warning if it would overwrite an existing file.

    Parameters
    ----------
    output_model_file : str
        Name of the output model file
    input_model_file : str
        Name of the input model file
    """
    if output_model_file is None:
        value_error = "No output model file provided via --output_model_file argument."
        raise ValueError(value_error)
    _, output_model_ext = os.path.splitext(output_model_file)
    if output_model_ext != ".pt":
        value_error = (
            f"TorchScript output model file '{output_model_file}' has extension"
            f" {output_model_ext} but .pt was expected."
        )
        raise ValueError(value_error)
    if input_model_file == output_model_file:
        value_err = (
            f"TorchScript output model file name '{output_model_file}' coincides with"
            f" PyTorch input model file name '{input_model_file}'. It would be"
            " overwritten."
        )
        raise ValueError(value_err)
    if os.path.exists(output_model_file):
        warning = (
            "A file already exists with TorchScript output model file name"
            f" '{output_model_file}'. It will be overwritten."
        )
        warnings.warn(warning, stacklevel=2)


def validate_output_tensors(expected_tensor, result_tensor):
    """Check the output tensors from the TorchScript model match the expected tensors.

    Parameters
    ----------
    expected_tensor : torch.Tensor or tuple of torch.Tensor
        The expected output tensor(s) from the TorchScript model, as obtained by running
        the original PyTorch model on the input tensors.

    result_tensor : torch.Tensor or tuple of torch.Tensor
        The output tensor(s) from the TorchScript model, as obtained by running the
        TorchScript model on the input tensors.

    Notes
    -----
    Floating point outputs are compared up to the default tolerances of
    `torch.testing.assert_close` for their dtype, rather than exactly. Traced models
    are frozen by pt2ts, and freezing folds operations together (e.g., batch norm
    into the preceding convolution), which changes the results by rounding error.
    Shapes and dtypes must match exactly; matching NaNs are treated as equal.
    """
    if not isinstance(result_tensor, tuple):
        result_tensor = (result_tensor,)
    if not isinstance(expected_tensor, tuple):
        expected_tensor = (expected_tensor,)
    for result, expected in zip(result_tensor, expected_tensor, strict=True):
        try:
            torch.testing.assert_close(result, expected, equal_nan=True)
        except AssertionError as mismatch:
            model_error = (
                "Saved Torchscript model is not performing as expected.\n"
                "Consider using scripting if you used tracing, or investigate further."
                f"\n{mismatch}"
            )
            raise RuntimeError(model_error) from mismatch


def validate_model_device_types(model):
    """Check the model parameters are on the same device type.

    The check is skipped for models without parameters (see `_first_parameter`).

    Parameters
    ----------
    model : torch.nn.Module
        The TorchScript model to be tested.
    """
    first_parameter = _first_parameter(model)
    if first_parameter is None:
        return
    device_type = first_parameter.device.type
    for parameter in model.parameters():
        if parameter.device.type != device_type:
            raise RuntimeError(
                "The model has parameters on different devices (model on"
                f" '{device_type}' vs. parameters on '{parameter.device.type}')."
                " Ensure all model parameters are on the same device and try again."
            )


def validate_model_device_indices(model):
    """Check the model parameters are on devices with the same indices.

    The check is skipped for models without parameters (see `_first_parameter`).

    Parameters
    ----------
    model : torch.nn.Module
        The TorchScript model to be tested.
    """
    first_parameter = _first_parameter(model)
    if first_parameter is None:
        return
    device_index = first_parameter.device.index
    for parameter in model.parameters():
        if parameter.device.index != device_index:
            raise RuntimeError(
                "The model has parameters on devices with different indices (model on"
                f" device with index '{device_index}' vs. parameters on device with"
                f" index '{parameter.device.index}'). Ensure all model parameters are"
                " on the same device and try again."
            )


def validate_device_types(model, input_tensors):
    """Check the model and input tensors are on the same device type.

    The check is skipped for models without parameters (see `_first_parameter`).

    Parameters
    ----------
    model : torch.nn.Module
        The TorchScript model to be tested.

    input_tensors : tuple of torch.Tensor
        The input tensors used for testing the model.
    """
    first_parameter = _first_parameter(model)
    if first_parameter is None:
        return
    device_type = first_parameter.device.type
    for i, input_tensor in enumerate(input_tensors):
        if device_type != input_tensor.device.type:
            raise RuntimeError(
                f"The model is on a different device from input tensor {i}"
                f" (model on '{device_type}' vs. input tensor on"
                f" '{input_tensor.device.type}'). Ensure they are"
                " on the same device and try again."
            )


def validate_device_indices(model, input_tensors):
    """Check the model and input tensors are on devices with the same index.

    The check is skipped for models without parameters (see `_first_parameter`).

    Parameters
    ----------
    model : torch.nn.Module
        The TorchScript model to be tested.

    input_tensors : tuple of torch.Tensor
        The input tensors used for testing the model.
    """
    first_parameter = _first_parameter(model)
    if first_parameter is None:
        return
    device_index = first_parameter.device.index
    for i, input_tensor in enumerate(input_tensors):
        if device_index != input_tensor.device.index:
            raise RuntimeError(
                f"The model is on a device with a different index from input tensor {i}"
                f" (model on device with index '{device_index}' vs. input tensor on"
                f" device with index '{input_tensor.device.index}'). Ensure they are"
                " on the same device and try again."
            )
