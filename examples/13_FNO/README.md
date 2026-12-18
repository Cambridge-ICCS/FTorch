# Example 13 - Fourier Neural Operator (FNO)

This example demonstrates how to couple a more realistic, trained, model to Fortran:
a 1D Fourier Neural Operator (FNO).

The task is deliberately simple. The network is trained to learn the function
`sin(2πx)` on a uniform grid of 32 points, so that the focus is on the FTorch
workflow rather than on the difficulty of the learning problem.


## Description

A Python file `fno1d.py` is provided that defines a 1D FNO (`FNO1d`), built from
spectral convolution layers (`SpectralConv1d`) that make use of Fourier transforms.
The model takes an input of shape `(batch, 32, 2)`, where the two channels are a dummy
input value and the grid coordinate `x`, and returns an output of shape `(batch, 32, 1)`.
Running this file as a script will write out an untrained model, and an example input
tensor, in PyTorch's `.pt` file format, and check the shape of the output.

A script `fno1d_train.py` trains the model to reproduce `sin(2πx)`, checks the accuracy
of the trained model, and overwrites the model file with the trained weights.

The `pt2ts` tool is used to convert the model file to the TorchScript format.

A series of files `fno1d_infer_<LANG>` then bind from other languages to run the
TorchScript model in inference mode and check that the result is close to `sin(2πx)`.

## Dependencies

To run this example requires:

- CMake
- Fortran compiler
- FTorch (installed as described in main package)
- Python 3

## Running

To run this example, first install FTorch as described in the main
documentation, making use of the `examples` optional dependencies. See the
[user guide section](https://cambridge-iccs.github.io/FTorch/page/installation/general.html#python-dependencies)
on Python dependencies for details.

You can check that everything is working by running `fno1d.py`:
```
python3 fno1d.py
```
This defines the net and runs it with a random input tensor of shape `(1, 32, 2)`,
checking that the output has shape `(1, 32, 1)`.
You should find that the PyTorch model file `pytorch_fno_model_cpu.pt` and the
input tensor file `pytorch_fno_input_tensor_cpu.pt` are created.

Next, train the model by running:
```
python3 fno1d_train.py
```
This trains the model for 100 epochs, printing the loss every 10 epochs, and then
validates it against fresh data. If the mean squared error is below the threshold
it prints:
```
Test passed: Predicted sine wave accurately!
```
A plot of the prediction is saved as `train_fno1d.png`, and the trained weights
are saved to `pytorch_fno_model_cpu.pt`, replacing the untrained model, together
with a suitable input tensor in `pytorch_fno_input_tensor_cpu.pt`.

To convert the trained FNO model to TorchScript run the `pt2ts` script:
```
pt2ts FNO1d \
  --model_definition_file fno1d.py \
  --input_model_file pytorch_fno_model_cpu.pt \
  --input_tensor_file pytorch_fno_input_tensor_cpu.pt \
  --output_model_file torchscript_fno_model_cpu.pt
```
This should produce `torchscript_fno_model_cpu.pt`.

You can check that everything is working by running the `fno1d_infer_python.py` script:
```
python3 fno1d_infer_python.py --filepath .
```
This reads the model in from the TorchScript file and runs it on the grid
`x = linspace(0, 1, 32)`. It computes the total absolute error with respect to
`sin(2πx)`, and raises an error if this exceeds the tolerance. The result is plotted
and saved as `train_fno1d_infer.png`. For example:
```
Input example shape: torch.Size([1, 32, 2])
Total absolute error = 0.168438 — within tolerance.
```

At this point we no longer require Python, so can deactivate the virtual environment:
```
deactivate
```

To call the saved FNO model from Fortran we need to compile the `fno1d_infer_fortran`
file.
This can be done using the included `CMakeLists.txt` as follows:
```
mkdir build
cd build
cmake .. -DCMAKE_PREFIX_PATH=<path/to/your/installation/of/library/> -DCMAKE_BUILD_TYPE=Release
cmake --build .
```

(Note that the Fortran compiler can be chosen explicitly with the `-DCMAKE_Fortran_COMPILER` flag,
and should match the compiler that was used to locally build FTorch.)

To run the compiled code calling the saved FNO TorchScript from Fortran run the
executable with an argument of the saved model file:
```
./fno1d_infer_fortran ../torchscript_fno_model_cpu.pt
```

This runs the model with the same input as the Python example, and should produce
output similar to the following:
```
 Input array shape:            1          32           2
Total error =  1.6844E-01 — within tolerance.
 All predictions within tolerance.
 FNO example ran successfully
```
The total absolute error is consistent with the earlier Python result.

You will also likely need to add the location of the dynamic library files
(`.so` or `.dylib` files) that we will link against at runtime to your `LD_LIBRARY_PATH`:
```
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:</path/to/library/installation>/lib
```
or `DYLD_LIBRARY_PATH` on Mac:
```
export DYLD_LIBRARY_PATH=$DYLD_LIBRARY_PATH:</path/to/library/installation>/lib
```

## Further options

To explore the functionalities of this example:

- Change the number of Fourier modes or the width of the network in `fno1d.py` and
  see how this affects the accuracy of the trained model.
- Modify `fno1d_train.py` to train on a more challenging dataset, such as sine waves
  with varying amplitude, frequency, and phase, and adapt the inference code to match.
- Try saving the model through tracing rather than scripting by adding the `--trace`
  option to `pt2ts`.
