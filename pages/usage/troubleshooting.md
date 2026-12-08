title: Troubleshooting
author: Jack Atkinson
date: Last Updated: September 2026

## FAQ

If you are experiencing problems building or using FTorch please see below for guidance on common problems or queries.

- [Usage](#usage)
- [Common Errors](#common-errors)
    - [No specific subroutine](#no-specific-subroutine-using-temporaries)
    - [Segmentation faults](#segmentation-faults)
     - [Unit test segfaults with flang](#unit-test-segfaults-with-flang)
    - [PyTorch-bundled libgfortran](#pytorch-bundled-libgfortran)
    - [Compiler-specific issues](#compiler-specific-issues)
- [Common warnings](#common-warnings)
- [Migrating from v1 to v2](#migrating-from-v1-to-v2)


### Usage

##### Why are inputs/outputs to/from torch models arrays?

The reason input and output tensors to/from
[[ftorch_model(module):torch_model_forward(subroutine)]] are contained in arrays
is because it is possible to pass multiple input tensors to the `forward()`
method of a torch net, and it is possible for the net to return multiple output
tensors.

The nature of Fortran means that it is not possible to set an arbitrary number
of inputs to the [[ftorch_model(module):torch_model_forward(subroutine)]]
subroutine, so instead we use a single array of input tensors which _can_ have
an arbitrary length. Similarly, a single array of output tensors is used.

Note that this does not refer to batching data.
This should be done in the same way as in Torch; by extending the dimensionality of
the input tensors.

##### Do I need to set `torch.inference_mode()`, `torch.no_grad()`, or `torch.eval()` somewhere like in PyTorch?

By default we disable gradient calculations for tensors and models and place models in
evaluation mode for efficiency.
These can be adjusted using the `requires_grad` and `is_training` optional arguments
in the Fortran interface. See the [API procedures documentation](|url|/lists/procedures.html)
for [[ftorch_tensor(module):torch_tensor_from_array(interface)]] and
[[ftorch_model(module):torch_model_load(subroutine)]] etc. for details.


### Common Errors

#### No specific subroutine: using temporaries

FTorch makes heavy use of Fortran `interfaces` to `module procedure`s to achieve
[overloading of subroutines](https://fortran-lang.org/learn/oop_features_in_fortran/object_based_programming_techniques/)
such that for users do not need to call a different subroutine for each rank or type
of tensor.

If you make a call to a subroutine that fails to match anything in the interface
you will face a compile-time error of the form:
```
    42 |   call torch_tensor_from_array(tensor, in_data, torch_kCPU, permute_dims=tensor_permute)
       |                                                                            1
Error: There is no specific subroutine for the generic 'torch_tensor_from_array' at (1)
```

The first thing to do in this instance is to inspect the interface you are trying to
call, and instead attempt to call the specific procedure (rank and dtype) you expect to use.
This can often provide more instructive error messages about what you are doing
incorrectly.

Such errors can also occur if you pass a temporary array where the procedure expects
to receive a Fortran array with the `target` property. For example:
```
   34 |   call torch_tensor_from_array(a, [1.0_wp], torch_kCPU, requires_grad=.true.)
      |                                                                             1
Error: There is no specific subroutine for the generic ‘torch_tensor_from_array’ at (1)
```
That is, the second argument should be a Fortran array with the `target`
property, not the temporary array `[1.0_wp]`. This kind of thing was possible in
FTorch at v1.0 but has since been removed because it is erroneous. Similarly
for expressions involving `torch_tensor`s, e.g., products such as
```
   34 |   call torch_tensor_from_array(a, 1.0*in_data1, torch_kCPU, requires_grad=.true.)
      |                                                                                 1
Error: There is no specific subroutine for the generic ‘torch_tensor_from_array’ at (1)
```
and slices such as
```
    36 |   call torch_tensor_from_array(a, in_data1(1,:), torch_kCPU, requires_grad=.true.)
       |                                                                                  1
Error: There is no specific subroutine for the generic 'torch_tensor_from_array' at (1)
```

@note
If you recently upgraded FTorch and your call used `layout` as the third argument,
see the [Deprecated signature](#no-specific-subroutine-deprecated-torch_tensor_from_array-signature)
section below.
@endnote

#### No specific subroutine: Integer kinds used by FTorch

Another possible cause of compile-time errors is passing integers of the wrong
kind. FTorch uses explicit integer kinds from the `iso_fortran_env` intrinsic module:

* Tensor shapes and strides (e.g., the `tensor_shape` and `tensor_strides`
  arguments of the tensor constructors, and the return values of
  [[ftorch_tensor(module):torch_tensor_get_shape(function)]] and
  [[ftorch_tensor(module):torch_tensor_get_stride(function)]]) use 64-bit
  integers (`int64`).
* Tensor ranks, dimension counts (`ndims`), `device_index`, and `permute_dims`
  use 32-bit integers (`int32`). As this is the default integer kind on all
  supported platforms, plain integer literals and default integer variables can
  be used for these arguments.

For example, passing a default kind integer array as `tensor_shape` will raise:
```
   5 |   call torch_tensor_ones(a, 2, [10, 20], torch_kFloat32, torch_kCPU)
     |                                                                    1
Error: Type mismatch in argument 'tensor_shape' at (1); passed INTEGER(4) to INTEGER(8)
```
To fix this, declare shape arrays using `int64`:
```fortran
use, intrinsic :: iso_fortran_env, only: int64
integer(int64), parameter :: tensor_shape(2) = [10, 20]
```

Conversely, `permute_dims` expects a default (32-bit) integer array, so passing
an `int64` array will raise the 'no specific subroutine' error described above:
```
   8 |   call torch_tensor_from_array(b, in_data, torch_kCPU, permute_dims=perm)
     |                                                                         1
Error: There is no specific subroutine for the generic 'torch_tensor_from_array' at (1)
```
Use a default integer array for `permute_dims`, e.g., `permute_dims=[2, 1]`.

@note
If you recently upgraded FTorch and your call used `layout` as the third argument,
see the [Deprecated signature](#no-specific-subroutine-deprecated-torch_tensor_from_array-signature)
section below.
@endnote

#### No specific subroutine: Deprecated `torch_tensor_from_array` signature

The update of FTorch to v2.0 brought in a breaking API change to
[[ftorch_tensor(module):torch_tensor_from_array(interface)]].
If you see this error after upgrading FTorch:
```
Error: There is no specific subroutine for the generic 'torch_tensor_from_array' at (1)
```
and you are passing `layout` as the third argument after `data`, the interface
has changed.
The `layout` argument has been deprecated and superseded by `permute_dims`,
which appears after `device_type`, and is optional. The old layout signature and
functionality has been moved to a separate interface
[[ftorch_tensor(module):torch_tensor_from_array_legacy(interface)]], which
is deprecated and will be removed in a future version.

@note
If the error is for a different reason (e.g., passing a temporary array, expression,
or slice as an argument, or mismatching integer kinds), see the sections above.
@endnote

The recommended fix is to update your calls to the new signature in one of the following ways:

If your Fortran and Torch arrays used the default layout indexing (`[1, 2, ..., n]`)
you can omit `layout` and `permute_dims` entirely:
```fortran
! Old
call torch_tensor_from_array(tensor, data, [1, ..., n], torch_kCPU)

! New
call torch_tensor_from_array(tensor, data, torch_kCPU)
```

If you were doing a transpose of a square tensor update your call to use `permute_dims`:
```fortran
! Old
call torch_tensor_from_array(tensor, data, [n, ..., 1], torch_kCPU)

! New
call torch_tensor_from_array(tensor, data, torch_kCPU, permute_dims=[n, ..., 1])
```

If you rely on unintended behaviour of `layout` then the old call is still available
through [[ftorch_tensor(module):torch_tensor_from_array_legacy(interface)]], but
note that this will be removed completely in the future:

```fortran
! Old
call torch_tensor_from_array(tensor, data, tensor_layout, torch_kCPU)

! New
call torch_tensor_from_array_legacy(tensor, data, tensor_layout, torch_kCPU)
```

If you need deeper control over exactly how you want the data to appear in Torch
(the shape and strides) and know what you are doing with memory and array layouts,
you can use [[ftorch_tensor(module):torch_tensor_from_blob(subroutine)]].


#### Segmentation faults

##### Missing import for overloaded assignment operator

Whenever you execute code involving
[[ftorch_tensor(module):torch_tensor(type)]]s on each side of an equals sign,
the overloaded assignment operator should be triggered. As such, if you aren't
using the bare `use ftorch` import then you should ensure you specify
`use ftorch, only: assignment(=)` (as well as any other module members you
require). See the [tensor documentation](|page|/usage/tensor.html) for more details.

##### Unit test segfaults with flang

If FTorch unit tests segfault when built with `flang`, a common cause is an
older `pFUnit` version which then exposes a bug in `flang`.

The solution is to use `pFUnit v4.18.2` or newer, then reconfigure and rebuild FTorch (and its unit
tests), e.g., specifying to `cmake` an explicit path to the newer `pFUnit` (e.g.
`-DCMAKE_INSTALL_PREFIX="path/pfunit-4.18.2`).


#### PyTorch-bundled libgfortran

PyTorch 2.15 wheels bundle an old `libgfortran.so.5` in `torch/lib`.
Because FTorch puts the Torch library directory in the RPATH of `libftorch.so`
and executables, this bundled copy can be found before the system gfortran
runtime, causing anything built with a newer gfortran to fails at load time
with an error such as:
```
.../torch/lib/libgfortran.so.5: version `GFORTRAN_10' not found (required by libftorch.so)
```

When running executables built against FTorch, apply a preload:
```sh
export LD_PRELOAD=$(gfortran -print-file-name=libgfortran.so.5)
./your_executable
```
to ensure that your system gfortran is found first.


#### Compiler-specific issues

##### Intel compiler

When building FTorch with the LLVM-based or legacy Intel compilers - `ifx` or
`ifort`, respectively - there are two gotchas to be aware of:

1. **Include `-fpscomp logicals` in the Fortran flags.**
   This ensures the Fortran logicals are compatible with those used by PyTorch.
   To achieve this when building FTorch with CMake, pass
   `-DCMAKE_Fortran_FLAGS="-fpscomp logicals"`.

2. **Include `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` in the C++ flags.**
   This suppresses warnings related to mismatched compiler versions between the
   Intel compilers and those used to build LibTorch. To achieve this when
   building FTorch with CMake, pass
   `-DCMAKE_CXX_FLAGS="-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"`.


##### NVIDIA compiler

When building FTorch with the NVIDIA compiler suite (a.k.a. NVHPC) - `nvc`,
`nvc++`, and `nvfortran` - there are several gotchas to be aware of:

1. **Include `-Mdetail` in the Fortran flags.**
   This is required to handle pointers to contiguous arrays in the way that
   FTorch does. To achieve this when building FTorch with CMake, pass
   `-DCMAKE_Fortran_FLAGS="-Mdetail"`.

2. **Use version 26.1 or newer.**
   This was the version in which the `-Mdetail` flag was introduced. Without
   this, the current version of FTorch will not compile under `nvfortran`.

3. **Include `-D__rdtsc=__builtin_ia32_rdtsc` in the C++ flags.**
   This is required due to a quirk of how the `nvc++` compiler presents itself
   and how this is interpreted by PyTorch in
   [https://github.com/pytorch/pytorch/blob/main/c10/util/ApproximateClock.h](https://github.com/pytorch/pytorch/blob/main/c10/util/ApproximateClock.h).
   To achieve this when building FTorch with CMake, pass
   `-DCMAKE_CXX_FLAGS="-D__rdtsc=__builtin_ia32_rdtsc"`.

4. **Disable FTorch's unit tests.**
   The Nvidia compiler is currently incompatible with pFUnit, which is used for
   FTorch's unit test suite. To achieve this when building FTorch with CMake,
   either disable the unit tests but keep the integration tests enabled with
   `-DFTORCH_BUILD_UNIT_TESTS=FALSE -DFTORCH_BUILD_INTEGRATION_TESTS=TRUE` or
   disable all tests with `-DCMAKE_BUILD_TESTS=FALSE`.


##### Flang compiler

When building FTorch with the `flang` compiler from the LLVM project, there is
one gotcha to be aware of:

1. **Use pFUnit version 4.18.2 or newer when building unit tests.**
   See section on
   [unit test segfaults with flang](#unit-test-segfaults-with-flang) for
   details.

##### LFortran compiler

When building FTorch with the LFortran compiler, there are two gotchas to be
aware of:

1. **Use a commit from 3rd November 2026 or later**
   This will allow you to pick up the fix for
   [https://github.com/lfortran/lfortran/issues/16568](https://github.com/lfortran/lfortran/issues/16568)
   in
   [86ae6cc](https://github.com/lfortran/lfortran/commit/86ae6cc18f1ba304030f3b2922c40426ecf56b8c).

2. **Disable FTorch's unit tests.**
   Attempting to build pFUnit with LFortran currently gives an error:
   `'Unrecognized Fortran compiler.  Please use ifort, gfortran, NAG, PGI, or XL.'`
   This stops you from building FTorch's unit tests because they require pFUnit
   and it is not possible to link unit tests compiled with LFortran to a pFUnit
   installation built with a different compiler. To disable the unit tests when
   building FTorch with CMake, either disable the unit tests but keep the
   integration tests enabled with
   `-DFTORCH_BUILD_UNIT_TESTS=FALSE -DFTORCH_BUILD_INTEGRATION_TESTS=TRUE` or
   disable all tests with `-DCMAKE_BUILD_TESTS=FALSE`.

### Common warnings

#### Structure constructor finalizer with Fortran 2008

If you are building FTorch with gfortran and are specifying the Fortran 2008
standard (e.g., with the compiler flag `-std=f2008` or by default) then you may
get compiler warnings of the form:
```
Warning: The structure constructor at (1) has been finalized. This feature was removed by f08/0011. Use -std=f2018 or -std=gnu to eliminate the finalization.
```
These warn that the structure finalizer of the
[[ftorch_tensor(module):torch_tensor(type)]] derived type is triggered when a tensor
goes out of scope, despite the fact that this feature was removed from the 2008
standard. That is, the [[ftorch_tensor(module):torch_tensor_delete(subroutine)]]
subroutine is called so that the associated memory is automatically freed.
Firstly, this is the behaviour that we want so we should not be too concerned.
Secondly, structure finalizers are not used anywhere in FTorch, so we believe
this warning to be errorneous. Use of the structure constructor for the
`torch_tensor` type would be something like
```fortran
program
  use, intrinsic :: iso_c_binding, only: c_null_ptr
  use ftorch
  implicit none
  type(torch_tensor) :: tensor

  tensor = torch_tensor(c_null_ptr)
end program
```
While this code would compile successfully, the warning mentioned above would be
raised.

@warning
The code snippet above is **not** the intended way to create a tensor. The
intended way is to use the provided API procedures such as
[[ftorch_tensor(module):torch_tensor_from_array(interface)]] or
[[ftorch_tensor(module):torch_tensor_ones(subroutine)]]. The code snippet above is
only intended to illustrate the use of the structure constructor and the
associated warning.
@endwarning

See the [tensor documentation](|page|/usage/tensor.html#deallocation) for more
details on the memory management of tensors and the use of the finalizer. For
technical details on `f08/0011`, we refer to
[https://wg5-fortran.org/N2001-N2050/N2006.txt](https://wg5-fortran.org/N2001-N2050/N2006.txt).


## Migrating from v1 to v2

FTorch v2.0 introduced a small number of breaking changes to the Fortran API.
If you are upgrading an existing codebase from FTorch v1.x you may need to make
the following updates.

#### Renamed `torch_tensor` type-bound methods

The type-bound methods of the
[[ftorch_tensor(module):torch_tensor(type)]] type were renamed to match the
Torch API, dropping the `get_` prefix:

| Old (v1)              | New (v2)          |
|-----------------------|-------------------|
| `tensor%get_rank()`   | `tensor%rank()`   |
| `tensor%get_shape()`  | `tensor%shape()`  |
| `tensor%get_stride()` | `tensor%stride()` |
| `tensor%get_dtype()`  | `tensor%dtype()`  |
| `tensor%get_device_type()`  | `tensor%device_type()`  |
| `tensor%get_device_index()` | `tensor%device_index()` |

Note that only the type-bound (i.e., `%`) method names changed. The standalone
procedures such as
[[ftorch_tensor(module):torch_tensor_get_rank(function)]] and
[[ftorch_tensor(module):torch_tensor_get_shape(function)]] retain their
original names and are unaffected.

If you see compile errors reporting that a tensor has no type-bound procedure
named, e.g., `get_rank` after upgrading, apply the rename above.

#### `layout` argument of `torch_tensor_from_array` replaced by `permute_dims`

The positional `layout` argument of
[[ftorch_tensor(module):torch_tensor_from_array(interface)]] has been replaced
by an optional `permute_dims` keyword argument with semantics matching
`torch.permute()`. In many cases the `layout` argument can simply be dropped. See the
[detailed migration guidance](#no-specific-subroutine-deprecated-torch_tensor_from_array-signature)
above for solutions covering various cases.

The old `layout` signature remains available via the deprecated
[[ftorch_tensor(module):torch_tensor_from_array_legacy(interface)]], which can
be imported from the `ftorch` module and will be removed in a future release.

#### Integer kinds

FTorch now uses explicit Fortran integer kinds from `iso_fortran_env` rather
than C types. Tensor shapes and strides use 64-bit integers (`int64`), whilst
dimension counts, `device_index`, and `permute_dims` use default (32-bit)
integers. See the
[integer kinds guidance](#no-specific-subroutine-integer-kinds-used-by-ftorch)
above for details and common error messages.

#### Build requirements

FTorch now requires a C++ compiler with full C++20 support, as required by
recent PyTorch versions. As a result, gfortran versions 9 and 10 are no longer
supported; please use GCC 11 or newer. See the
[installation documentation](|page|/installation/general.html) for details.
