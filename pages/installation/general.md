title: Installation and Build
author: Jack Atkinson
date: Last Updated: December 2026

## Installation and Build

Installation of FTorch is normally performed using the CMake build system.
This is controlled by the `CMakeLists.txt` file in the root FTorch directory.
The library can also be compiled as an [fpm](https://fpm.fortran-lang.org/) package,
as described in [Alternative build with fpm](#alternative-build-with-fpm).

- [Dependencies](#dependencies)
- [Basic Installation Instructions](#basic-installation-instructions)
- [CMake Build Options](#cmake-build-options)
- [Building FTorch as a Shared vs. Static library](#building-ftorch-as-a-shared-vs-static-library)
- [Alternative build with fpm](#alternative-build-with-fpm)


### Dependencies

To install FTorch using the default CMake build system requires the following:

- [CMake](https://cmake.org/) >= 3.18
- Fortran (2008 standard compliant), C++ (must fully support C++20), and C compilers
- [LibTorch](https://pytorch.org/cppdocs/installing.html)[^1] or [PyTorch](https://pytorch.org/) <= 2.15[^2]
- TorchVision and NumPy (required for examples)

For instructions on how to install PyTorch, TorchVision, and NumPy, see the
[Python dependencies](#python-dependencies) section below.

For instructions on how to install PyTorch and additional Python dependencies
for FTorch's examples, see the [Python dependencies](#python-dependencies)
section below.

[^1]: 
    _The minimal example provided downloads the CPU-only Linux Nightly binary.
    [Alternative versions](https://pytorch.org/get-started/locally/) to match hardware
    may be required._

[^2]: 
    _FTorch currently depends on TorchScript, which was removed from PyTorch in
    version 2.16. Therefore, we require PyTorch to be at most version 2.15 until
    we have updated to use the successor to TorchScript._

#### Python dependencies

If LibTorch is not installed then FTorch requires PyTorch to be installed.
FTorch's `pt2ts` utility script has PyTorch as a hard requirement, as well as
the `ftorch_utils` Python module included in the FTorch repo. To install
PyTorch and `ftorch_utils`, run
```sh
pip install . --extra-index-url <pytorch-wheel-download-url>
```
where `<pytorch-wheel-download-url>` is determined based on the
[matrix](https://pytorch.org/get-started/locally/) on the PyTorch website.

We recommend also installing the additional dependencies for FTorch's examples
(TorchVision, matplotlib, NumPy, and mpi4py) in the same command. This can be
achieved by including the `examples` optional dependencies, as follows:
```sh
pip install .[examples] --extra-index-url <pytorch-wheel-download-url>
```

If you don't want to install `ftorch_utils` then you can install FTorch's
`torch` and `torchvision` dependencies using
```sh
pip install torch torchvision --index-url <pytorch-wheel-download-url>
```

@note
We recommend installing `torch` and `torchvision` in the same command such as
would be done in the third command above. Doing so ensures that they are
configured in the same way. If you have installed the `ftorch_utils` module with
the `examples` optional dependencies as in the second command above then there
is no need to worry about this because they are both included as dependencies.
@endnote

#### Additional dependencies of the test suite

FTorch's test suite has some additional dependencies.

- Unit tests require the unit testing framework
  [pFUnit](https://github.com/Goddard-Fortran-Ecosystem/pFUnit).
- FTorch's test suite requires that [PyTorch](https://pytorch.org/) has been
  installed, as opposed to LibTorch. See the
  [Python dependencies](#python-dependencies) section above for details on how
  to do this.
- Other Python modules are installed automatically upon building specific tests,
  namely `mpi4py` for the MPI example.


### Basic Installation Instructions

The following instructions assume a Unix system.
For installation on Windows, Apple Silicon, Conda Environments, or Codespaces refer to
the [system-specific guidance](|page|/installation/systems.html) as the process may differ.

To build the library, first clone it from GitHub to your local machine using either ssh:
```bash
git clone git@github.com:Cambridge-ICCS/FTorch.git
```
or https:
```bash
git clone https://github.com/Cambridge-ICCS/FTorch.git
```

Then navigate to the FTorch directory and create a build directory:
```bash
cd FTorch
mkdir build
cd build
```

From here invoke CMake with the `Release` build type option, plus any other options as
required from the [table below](#cmake-build-options).
Note: you will likely _need_ to provide at least the `CMAKE_PREFIX_PATH` flag
plus any other options to enforce a consistent build on your machine:
```bash
cmake .. -DCMAKE_BUILD_TYPE=Release
```

Finally build and install the library using:
```bash
cmake --build . --target install
```
or, if you want to separate these steps:
```bash
cmake --build .
cmake --install .
```

Note: _If using a machine capable of running multiple jobs this can be sped up by
adding `--parallel [<jobs>]` or `-j [<jobs>]` to the cmake build command.
See the [CMake documentation](https://cmake.org/cmake/help/latest/manual/cmake.1.html#cmdoption-cmake-build-j)
for more information._

Installation will place the following directories at the install location:

* `include/` - contains C header and Fortran mod files
* `lib/` - contains `cmake` directory and `.so`/`.a` files  
  Note: _Depending on your system and architecture `lib` may be `lib64`, and 
  you may have `.dll` files or similar._


### CMake build options

The following CMake flags are available and can be passed as arguments through `-D<Option>=<Value>`
in order to tailor your build:

| Option                                                                                            | Value                                   | Description                                                                                                                                                                |
| ------------------------------------------------------------------------------------------------- | ----------------------------            | --------------------------------------------------------------                                                                                                             |
| [`CMAKE_Fortran_COMPILER`](https://cmake.org/cmake/help/latest/variable/CMAKE_LANG_COMPILER.html) | `gfortran` / `ifx` / `ifort`            | Specify a Fortran compiler to build the library with. This should match the Fortran compiler you're using to build the code you are calling this library from.[^3] |
| [`CMAKE_C_COMPILER`](https://cmake.org/cmake/help/latest/variable/CMAKE_LANG_COMPILER.html)       | `gcc` / `icx` / `icc`                   | Specify a C compiler to build the library with.[^3]                                                                                                                |
| [`CMAKE_CXX_COMPILER`](https://cmake.org/cmake/help/latest/variable/CMAKE_LANG_COMPILER.html)     | `g++` / `icx` / `icpc`                  | Specify a C++ compiler to build the library with.[^3]                                                                                                              |
| [`CMAKE_PREFIX_PATH`](https://cmake.org/cmake/help/latest/variable/CMAKE_PREFIX_PATH.html)        | `</path/to/libTorch/>`                  | Location of Torch installation[^4]                                                                                                                                 |
| [`CMAKE_INSTALL_PREFIX`](https://cmake.org/cmake/help/latest/variable/CMAKE_INSTALL_PREFIX.html)  | `</path/to/install/lib/at/>`            | Location at which the library files should be installed. By default this is `/usr/local`                                                                                   |
| [`CMAKE_BUILD_TYPE`](https://cmake.org/cmake/help/latest/variable/CMAKE_BUILD_TYPE.html)          | `Release` / `Debug`                     | Specifies build type. The default is `Debug`, use `Release` for production code                                                                                            |
| `CMAKE_BUILD_TESTS`                                                                               | `TRUE` / `FALSE`                        | Specifies whether to compile FTorch's [test suite](|page|/developer/testing.html) as part of the build.[^5]                                                                                     |
| `FTORCH_BUILD_UNIT_TESTS`                                                                         | `ON` / `OFF`                            | Specifies whether to build the pFUnit-based unit tests. Defaults to `ON` when `CMAKE_BUILD_TESTS=TRUE`, otherwise `OFF`.                                                                          |
| `FTORCH_BUILD_INTEGRATION_TESTS`                                                                  | `ON` / `OFF`                            | Specifies whether to build the integration tests from `examples/`. Defaults to `ON` when `CMAKE_BUILD_TESTS=TRUE`, otherwise `OFF`.                                                               |
| `GPU_DEVICE`                                                                                      | `NONE` / `CUDA` / `HIP` / `XPU` / `MPS` | Specifies the target GPU architecture (if any)[^6]                                                                                                                |
| `MULTI_GPU`                                                                                      | `ON` / `OFF` | Specifies whether to build the tests that involve multiple GPU devices (`ON` by default if `CMAKE_BUILD_TESTS` and `GPU_DEVICE` are set).                                                                                                                |


[^3]:
    _This may need to be the full path to the compiler if CMake
    cannot locate it by default._

[^4]:
    _The path to the Torch installation needs to allow CMake to locate the relevant Torch CMake files.  
    If Torch has been [installed as LibTorch](https://pytorch.org/cppdocs/installing.html)
    then this should be the absolute path to the unzipped LibTorch distribution.
    If Torch has been installed as PyTorch in a Python [venv (virtual environment)](https://docs.python.org/3/library/venv.html),
    e.g. with `pip install torch`, then this should be  
    `</path/to/venv/>lib/python<3.xx>/site-packages/torch/`.  
    You can find the location of your torch install by importing torch from your Python environment (`import torch`) and running `print(torch.__file__)`_

[^5]:
    _To run the tests, your system's MPI must support `use mpi_f08`.  
    Note that `OpenMPI < v2.0` and `MPICH < v3.1` do not support this module._

[^6]:
    _This must match the installed PyTorch/Libtorch library. When installing with pip, the `index-url` flag can be used to ensure a CPU-only or GPU-enabled version is installed, e.g.
    ```
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    ```
    URLs for alternative versions can be found [here](https://pytorch.org/get-started/locally/)._


For example, to build using the GNU compilers and install to `$HOME/FTorchbin/`
we would need to run:
```bash
cmake .. \
-DCMAKE_BUILD_TYPE=Release \
-DCMAKE_Fortran_COMPILER=gfortran \
-DCMAKE_C_COMPILER=gcc \
-DCMAKE_CXX_COMPILER=g++ \
-DCMAKE_PREFIX_PATH=/path/to/venv/lib/python3.xx/site-packages/torch/ \
-DCMAKE_INSTALL_PREFIX=~/FTorchbin
```

Once this completes you should be able to generate the code and install using:
```bash
cmake --build . --target install
```


### Building FTorch as a Shared vs. Static library

FTorch can be built as either a shared or static library depending
on how you want to link it with your own application.

By default, FTorch builds as a shared library:
```bash
cmake -DBUILD_SHARED_LIBS=ON ...
```
This configuration dynamically links FTorch with its dependencies (including
LibTorch) at runtime. A shared build is recommended for *most* users because:

- Multiple programs can use the same FTorch installation.
- You can update FTorch without recompiling dependent executables.

If you prefer to include FTorch directly inside your executable, you can build
it statically:
```bash
cmake -DBUILD_SHARED_LIBS=OFF ...
```

A static build links all FTorch code directly into your application executable.
This can be useful when:

- You want a single self-contained executable.
- You are installing FTorch on an HPC system and intend to use it in an
application for which you want maximum reproducibility (i.e., the FTorch
version embedded in your application is "frozen").

To this second point on building FTorch as a static library, a brief
justification on applications for which this may be relevant is covered
[here](https://github.com/Cambridge-ICCS/FTorch/pull/448#issue-3544429539).

For more general details on shared and static libraries as well as their
trade-offs, see [shared vs. static
libraries](https://medium.com/@mohitk3000/c-libraries-unpacked-shared-libraries-vs-static-libraries-44764b85056a),
[a case for static
linking](https://ro-che.info/articles/2016-09-09-static-binaries-scientific-computing),
and [static linking considered
harmful](https://www.akkadia.org/drepper/no_static_linking.html)


@note
For discussion on how to build and link another code to the FTorch library see the
[generic usage example](|page|/usage/generic_example.html), and the detailed discussion
on the [HPC page](|page|/installation/hpc.html).
@endnote


### Alternative build with fpm

FTorch can also be compiled with the
[Fortran Package Manager (fpm)](https://fpm.fortran-lang.org/), using the
`fpm.toml` manifest in the root of the repository. This is currently a CPU-only
build and is intended for using FTorch as an fpm package or dependency. It does
not create the installable CMake and pkg-config files produced by the CMake
build described above.

Install fpm using the
[fpm installation instructions](https://fpm.fortran-lang.org/install/index.html).
It is also included in FTorch's Python dependencies, so the `pip install .`
command in [Python dependencies](#python-dependencies) provides it. The
compilers and LibTorch/PyTorch requirements are the same as for CMake. In
addition, MPI must be installed with wrappers and modules compatible with the
selected compilers because FTorch's fpm manifest declares an MPI dependency.

#### Configuration and compilation

The C++ compiler needs both LibTorch include directories and C++20 support,
whilst the linker needs the LibTorch library directory. For a PyTorch
installation in an active Python environment, set `Torch_DIR` to the root of the
Python torch package:
```bash
export Torch_DIR="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')"
```
For a standalone LibTorch installation, set `Torch_DIR` to the directory
containing its `include/` and `lib/` directories instead.

On Linux, add the Torch libraries to the runtime search path so that
executables built with fpm can find them:
```bash
export LD_LIBRARY_PATH="${Torch_DIR}/lib:${LD_LIBRARY_PATH}"
```

When using GNU Fortran with PyTorch 2.15 wheels, also preload the selected
compiler's Fortran runtime before invoking fpm or an FTorch executable. This
prevents PyTorch's bundled, older `libgfortran` from being selected instead:
```bash
export LD_PRELOAD=$(gfortran -print-file-name=libgfortran.so.5)
```
See the
[troubleshooting guidance](|page|/usage/troubleshooting.html#pytorch-bundled-libgfortran)
for further details.

From the root of the FTorch repository, a release build using the GNU compilers
can then be performed with:
```bash
fpm build \
  --profile release \
  --compiler gfortran \
  --c-compiler gcc \
  --cxx-compiler g++ \
  --flag "-std=f2018" \
  --cxx-flag "-std=c++20 -I${Torch_DIR}/include -I${Torch_DIR}/include/torch/csrc/api/include" \
  --link-flag "-L${Torch_DIR}/lib"
```

The options specify the following configuration:

- `--profile` selects the fpm `release` or `debug` build profile.
- `--compiler`, `--c-compiler`, and `--cxx-compiler` select a consistent set of
  Fortran, C, and C++ compilers. Use a compiler suite supported by FTorch.
- `--flag` supplies compiler-specific Fortran flags. For GNU, `-std=f2018` is
  shown above and `-std=f2008` is also supported. Other compilers require the
  appropriate standard-selection flag and any additional options described in
  [Compiler-specific issues](|page|/usage/troubleshooting.html#compiler-specific-issues).
- `--cxx-flag` must include `-std=c++20` (or the equivalent for the selected
  compiler) and both Torch include directories shown above.
- `--link-flag` must add the Torch `lib/` directory to the library search path.

The manifest already supplies the Torch libraries to link and the C preprocessor
macros for FTorch's device types. fpm writes the library archive and compiler
module files to compiler-specific directories under `build/`. Library
installation is disabled in the fpm manifest, so `fpm install` does not
currently provide an FTorch library installation equivalent to CMake. For
further manifest options, see the
[fpm manifest reference](https://fpm.fortran-lang.org/spec/manifest.html).

#### Unit tests

The pFUnit unit test suite is not currently available through fpm. pFUnit does
not provide an fpm package manifest, and automatic test discovery is disabled
in FTorch's root `fpm.toml`. Consequently, `fpm test` does not build or run the
FTorch unit tests. Use the
[CMake test instructions](|page|/developer/testing.html) to build and run the
unit and integration test suites.

#### Worked examples

The root fpm build does not automatically build or run the worked examples;
`auto-examples` is disabled because several examples require Python scripts and
model-conversion steps in addition to compiling Fortran. Standalone fpm
manifests are currently provided only for:

- [Tensor](https://github.com/Cambridge-ICCS/FTorch/tree/main/examples/01_Tensor),
- [SimpleNet](https://github.com/Cambridge-ICCS/FTorch/tree/main/examples/02_SimpleNet), and
- [Autograd](https://github.com/Cambridge-ICCS/FTorch/tree/main/examples/09_Autograd).

Run these from their respective directories with `fpm run` and the same compiler
and flag options used for `fpm build`. The Tensor and Autograd examples need no
additional preparation. For SimpleNet, generate and convert the model before
invoking fpm:
```bash
cd examples/02_SimpleNet
python simplenet.py
pt2ts SimpleNet \
  --model_definition_file simplenet.py \
  --input_model_file pytorch_simplenet_model_cpu.pt \
  --input_tensor_file pytorch_simplenet_input_tensor_cpu.pt \
  --output_model_file torchscript_simplenet_model_cpu.pt \
  --test
fpm run \
  --profile release \
  --compiler gfortran \
  --c-compiler gcc \
  --cxx-compiler g++ \
  --flag "-std=f2018" \
  --cxx-flag "-std=c++20 -I${Torch_DIR}/include -I${Torch_DIR}/include/torch/csrc/api/include" \
  --link-flag "-L${Torch_DIR}/lib" \
  -- torchscript_simplenet_model_cpu.pt
```

Each standalone example manifest currently identifies FTorch by a Git URL and
pinned revision, so fpm downloads that revision rather than using the library
built in the repository root. To test changes in a local checkout, replace the
Git dependency in the example's `fpm.toml` with:
```toml
[dependencies]
FTorch.path = "../.."
```

Examples without a standalone `fpm.toml`, and the complete integration test
suite, must currently be built with CMake.
