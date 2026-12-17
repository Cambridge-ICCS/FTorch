"""Unit tests for validation module."""

import os
import re
import warnings

import pytest
import torch

from ftorch_utils.validation import (
    validate_device_indices,
    validate_device_types,
    validate_input_model_file,
    validate_input_tensor_file,
    validate_model_device_indices,
    validate_model_device_types,
    validate_output_model_file,
    validate_output_tensors,
)


@pytest.fixture
def filename():
    """Ensure a temporary PyTorch file is deleted during both setup and teardown."""
    # Setup
    file_name = "tmp.pt"
    if os.path.exists(file_name):
        os.remove(file_name)
    yield file_name

    # Teardown
    if os.path.exists(file_name):
        os.remove(file_name)
    assert not os.path.exists(file_name)


class TestValidateInputModel:
    """Tests for validate_input_model_file."""

    def test_invalid_extension(self):
        """Check that an error is raised for invalid input model file extension."""
        expected = "PyTorch input model file 'model.py' has extension .py but .pt was expected."
        with pytest.raises(ValueError, match=expected):
            validate_input_model_file("model.py")

    def test_model_does_not_exist(self, filename):
        """Check that an error is raised if an input model file doesn't exist."""
        expected = f"PyTorch input model file '{filename}' cannot be found."
        with pytest.raises(FileNotFoundError, match=expected):
            validate_input_model_file(filename)


class TestValidateInputTensor:
    """Tests for validate_input_tensor_file."""

    def test_invalid_extension(self):
        """Check that an error is raised for invalid input tensor file extension."""
        expected = "PyTorch input tensor file 'tensor.py' has extension .py but .pt was expected."
        with pytest.raises(ValueError, match=expected):
            validate_input_tensor_file("tensor.py")

    def test_tensor_does_not_exist(self, filename):
        """Check that an error is raised if an input tensor file doesn't exist."""
        expected = f"PyTorch input tensor file '{filename}' cannot be found."
        with pytest.raises(FileNotFoundError, match=expected):
            validate_input_tensor_file(filename)


class TestValidateOutputModel:
    """Tests for validate_output_model_file."""

    def test_is_not_none(self):
        """Check that an error is raised for invalid output model file extension."""
        expected = "No output model file provided via --output_model_file argument."
        with pytest.raises(ValueError, match=expected):
            validate_output_model_file(None, "input.pt")

    def test_invalid_extension(self):
        """Check that an error is raised for invalid output model file extension."""
        expected = "TorchScript output model file 'output.py' has extension .py but .pt was expected."
        with pytest.raises(ValueError, match=expected):
            validate_output_model_file("output.py", "input.pt")

    def test_input_model_matching_file(self):
        """Check that an error is raised if the input and output file names match."""
        expected = (
            "TorchScript output model file name 'input.pt' coincides with PyTorch input"
            " model file name 'input.pt'. It would be overwritten."
        )
        with pytest.raises(ValueError, match=expected):
            validate_output_model_file("input.pt", "input.pt")

    def test_file_exists_warning(self, filename):
        """Check that a warning is raised if the output file name already exists."""
        # Create a fake model file
        with open(filename, "w+") as f:
            f.write("TEST FILE")

        # Check that the expected warning is raised
        expected = (
            f"A file already exists with TorchScript output model file name '{filename}'."
            " It will be overwritten."
        )
        with warnings.catch_warnings(record=True) as warning_list:
            warnings.simplefilter("always")
            validate_output_model_file(filename, "input.pt")
            assert len(warning_list) == 1
            assert issubclass(warning_list[0].category, UserWarning)
            assert str(warning_list[0].message) == expected


class TestValidateOutputTensors:
    """Tests for validate_output_tensors."""

    def test_matching(self):
        """Check that matching tensors are accepted."""
        try:
            validate_output_tensors(
                torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 3.0])
            )
        except RuntimeError:
            pytest.fail("validate_output_tensors raised RuntimeError unexpectedly!")

    def test_mismatching(self):
        """Check that mismatching tensors are rejected."""
        expected = (
            "Saved Torchscript model is not performing as expected.\n"
            "Consider using scripting if you used tracing, or investigate further."
        )
        with pytest.raises(RuntimeError, match=expected):
            validate_output_tensors(
                torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.1, 3.0])
            )

    def test_mismatching_number(self):
        """Check that mismatching numbers of tensors are rejected."""
        expected = "argument 2 is shorter than argument 1"
        with pytest.raises(ValueError, match=expected):
            validate_output_tensors(
                torch.tensor([1.0]), (torch.tensor([1.0]), torch.tensor([1.0]))
            )

    def test_tuple_matching(self):
        """Check that matching tuples of tensors are accepted."""
        try:
            validate_output_tensors(
                (torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])),
                (torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])),
            )
        except RuntimeError:
            pytest.fail("validate_output_tensors raised RuntimeError unexpectedly!")

    def test_tuple_mismatching(self):
        """Check that mismatching tuples of tensors are rejected."""
        expected = (
            "Saved Torchscript model is not performing as expected.\n"
            "Consider using scripting if you used tracing, or investigate further."
        )
        with pytest.raises(RuntimeError, match=expected):
            validate_output_tensors(
                (torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])),
                (torch.tensor([1.0, 2.0]), torch.tensor([3.1, 4.0])),
            )

    def test_rounding_difference(self):
        """Check that outputs differing only by rounding error are accepted."""
        expected = torch.tensor([1.0, -2.0, 3.0])
        validate_output_tensors(expected, expected * (1.0 + 1.0e-7))

    def test_frozen_conv_batchnorm(self):
        """Check a traced and frozen conv + batch norm model is accepted.

        Freezing folds the batch norm into the convolution, which changes the
        outputs by rounding error only.
        """
        torch.manual_seed(0)
        model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 3), torch.nn.BatchNorm2d(16)
        ).eval()
        with torch.no_grad():
            model[1].running_mean.uniform_(-1.0, 1.0)
            model[1].running_var.uniform_(0.5, 2.0)
        batch = torch.randn(2, 3, 16, 16)
        frozen = torch.jit.freeze(torch.jit.trace(model, batch))
        validate_output_tensors(model(batch), frozen(batch))

    def test_mismatching_shape(self):
        """Check that outputs which only match after broadcasting are rejected."""
        expected = "Saved Torchscript model is not performing as expected."
        with pytest.raises(RuntimeError, match=expected):
            validate_output_tensors(torch.ones(3), torch.ones(1))

    def test_matching_nan(self):
        """Check that NaNs in the same positions are accepted."""
        tensor = torch.tensor([1.0, float("nan")])
        validate_output_tensors(tensor, tensor.clone())


class TestValidateModelDevice:
    """Tests for validate_model_device_types and validate_model_device_indices."""

    def test_mismatching_cpu_cuda(self):
        """Check that mismatching device types in model parameters raise an error."""
        if torch.cuda.device_count() == 0:
            pytest.skip("No CUDA devices available, skipping test.")
        expected = (
            "The model has parameters on different devices (model on 'cpu' vs."
            " parameters on 'cuda'). Ensure all model parameters are on the same device"
            " and try again."
        )
        model = torch.nn.Sequential(
            torch.nn.Linear(2, 2).to("cpu"),
            torch.nn.Linear(2, 2).to("cuda"),
        )
        with pytest.raises(RuntimeError, match=re.escape(expected)):
            validate_model_device_types(model)

    def test_mismatching_cuda_index(self):
        """Check that mismatching device indices in model parameters raise an error."""
        if torch.cuda.device_count() < 2:
            pytest.skip("Insufficient CUDA devices available, skipping test.")
        expected = (
            "The model has parameters on devices with different indices (model on "
            " device with index '0' vs. parameters on device with index '1'). Ensure"
            " all model parameters are on the same device and try again."
        )
        model = torch.nn.Sequential(
            torch.nn.Linear(2, 2).to("cuda:0"),
            torch.nn.Linear(2, 2).to("cuda:1"),
        )
        with pytest.raises(RuntimeError, match=re.escape(expected)):
            validate_model_device_types(model)


class TestValidateDevice:
    """Tests for validate_device_types and validate_device_indices."""

    def test_matching_cpu(self):
        """Check that matching CPU device types are accepted."""
        try:
            validate_device_types(
                torch.nn.Linear(2, 2).to("cpu"), torch.tensor([1.0, 2.0, 3.0]).to("cpu")
            )
        except RuntimeError:
            pytest.fail("validate_device_types raised RuntimeError unexpectedly!")

    def test_matching_cuda(self):
        """Check that matching CUDA device types are accepted."""
        if torch.cuda.device_count() == 0:
            pytest.skip("No CUDA devices available, skipping test.")
        try:
            validate_device_types(
                torch.nn.Linear(2, 2).to("cuda"),
                torch.tensor([1.0, 2.0, 3.0]).to("cuda"),
            )
        except RuntimeError:
            pytest.fail("validate_device_types raised RuntimeError unexpectedly!")

    def test_mismatching_cpu_cuda(self):
        """Check that mismatching device types raise an error."""
        if torch.cuda.device_count() == 0:
            pytest.skip("No CUDA devices available, skipping test.")
        expected = (
            "The model is on a different device from input tensor 0 (model on 'cpu' vs."
            " input tensor on 'cuda'). Ensure they are on the same device and try"
            " again."
        )
        with pytest.raises(RuntimeError, match=re.escape(expected)):
            validate_device_types(
                torch.nn.Linear(2, 2).to("cpu"),
                torch.tensor([1.0, 2.0, 3.0]).to("cuda"),
            )

    def test_mismatching_cuda_index(self):
        """Check that mismatching device indices raise an error."""
        if torch.cuda.device_count() < 2:
            pytest.skip("Insufficient CUDA devices available, skipping test.")
        expected = (
            "The model is on a device with a different index from input tensor 0 (model"
            " device with index '0' vs. input tensor on device with index '1'). Ensure"
            " they are on the same device and try again."
        )
        with pytest.raises(RuntimeError, match=re.escape(expected)):
            validate_device_types(
                torch.nn.Linear(2, 2).to("cuda:0"),
                torch.tensor([1.0, 2.0, 3.0]).to("cuda:1"),
            )


class ParameterFreeNet(torch.nn.Module):
    """A model without any parameters."""

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Apply a scaled ReLU."""
        return 2.0 * torch.relu(batch)


def _frozen_traced_linear():
    """Trace and freeze a linear model, as `pt2ts --trace` does."""
    model = torch.nn.Linear(3, 3).eval()
    return torch.jit.freeze(torch.jit.trace(model, torch.ones(3)))


@pytest.mark.parametrize(
    "model_factory",
    [
        ParameterFreeNet,
        lambda: torch.jit.script(ParameterFreeNet()),
        _frozen_traced_linear,
    ],
    ids=["parameter_free", "parameter_free_scripted", "frozen_traced"],
)
class TestValidateModelWithoutParameters:
    """Device validation of models that have no parameters, e.g., frozen models."""

    def test_model_device_types(self, model_factory):
        """Check validate_model_device_types accepts a model without parameters."""
        validate_model_device_types(model_factory())

    def test_model_device_indices(self, model_factory):
        """Check validate_model_device_indices accepts a model without parameters."""
        validate_model_device_indices(model_factory())

    def test_device_types(self, model_factory):
        """Check validate_device_types accepts a model without parameters."""
        validate_device_types(model_factory(), (torch.ones(3),))

    def test_device_indices(self, model_factory):
        """Check validate_device_indices accepts a model without parameters."""
        validate_device_indices(model_factory(), (torch.ones(3),))
