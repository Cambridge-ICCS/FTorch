# Changelog

All [notable](https://cambridge-iccs.github.io/FTorch/page/developer/developer.html#versioning-and-changelog)
changes to the project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
For specific details see the [FTorch online documentation](https://cambridge-iccs.github.io/FTorch/page/developer.html#versioning-and-changelog).

## [Unreleased](https://github.com/Cambridge-ICCS/FTorch/compare/v2.0.0...HEAD)

### Added

- Added unit tests checking that derivatives computed through
  `torch_model_forward` match analytic values, with respect to both the input
  and the model parameters, in
  [#685](https://github.com/Cambridge-ICCS/FTorch/pull/685)
- Installed a CMake package version file so consumers can request a compatible
  FTorch version with `find_package` in
  [#677](https://github.com/Cambridge-ICCS/FTorch/pull/677)
- Pinned to PyTorch version 2.15 to keep TorchScript in
  [#675](https://github.com/Cambridge-ICCS/FTorch/pull/675)
- Added CI test suite workflows using the Nvidia compiler (both CPU and CUDA)
  in [#648](https://github.com/Cambridge-ICCS/FTorch/pull/648)
- Added automated link checking of the online documentation using
  [lychee](https://lychee.cli.rs/) in
  [#649](https://github.com/Cambridge-ICCS/FTorch/pull/649)
- Reverted changes to `src/` from
  [#648](https://github.com/Cambridge-ICCS/FTorch/pull/648) and temporarily
  disabled Nvidia CI workflows in
  [#652](https://github.com/Cambridge-ICCS/FTorch/pull/652)
- Added LFortran CI workflow in
  [#601](https://github.com/Cambridge-ICCS/FTorch/pull/601)
- Added gcc 16 to the GNU CI test matrix in
  [#669](https://github.com/Cambridge-ICCS/FTorch/pull/669)
- Added checks that the overloaded assignment and arithmetic operators are only
  applied to tensors with the same data type in
  [#683](https://github.com/Cambridge-ICCS/FTorch/pull/683)

### Changed

- The `requires_grad` argument of `torch_model_load` is now applied to the
  model parameters. Previously, loaded parameters always had
  `requires_grad=.true.`; they now default to `.false.`, so pass
  `requires_grad=.true.` when differentiating with respect to, or training, the
  model parameters in
  [#684](https://github.com/Cambridge-ICCS/FTorch/pull/684)
- The steps of each example test now run in order, using the CTest `DEPENDS`
  property, in
  [#687](https://github.com/Cambridge-ICCS/FTorch/pull/687)

### Removed

### Fixed

- Fixed the overloaded `**` operator for exponents of kind `int8`, `int16`,
  `int64` and `real64`, which were read with the wrong C type in
  [#662](https://github.com/Cambridge-ICCS/FTorch/pull/662)
- Fixed `pt2ts --test` crashing with `IndexError` for traced (frozen) and
  parameter-free models in
  [#665](https://github.com/Cambridge-ICCS/FTorch/pull/665)
- Fixed `pt2ts --test` comparing outputs by exact equality, which rejected
  correctly traced and frozen models, in
  [#666](https://github.com/Cambridge-ICCS/FTorch/pull/666)
- Fixed a crash when assigning an expression that requires grad to a tensor
  that has not been constructed, in
  [#673](https://github.com/Cambridge-ICCS/FTorch/pull/673)
- Made the tensor assignment operator elemental, so that assigning arrays of
  tensors copies each tensor instead of sharing (and double-freeing) the
  underlying C++ tensors, in
  [#674](https://github.com/Cambridge-ICCS/FTorch/pull/674)
- Fixed MPI example tests failing on ubuntu-26.04 runners: force the sockets
  libfabric provider for Intel MPI and run gfortran 11-14 jobs on ubuntu-24.04,
  in [#669](https://github.com/Cambridge-ICCS/FTorch/pull/669)
- Fixed a crash when assigning to a tensor that already requires grad, e.g.
  `Q = a * b` followed by `Q = c`, in
  [#680](https://github.com/Cambridge-ICCS/FTorch/pull/680)

### Patch Releases


## [2.0.0](https://github.com/Cambridge-ICCS/FTorch/releases/tag/v2.0.0) - 2026-10-12

[GitHub diff with v1.2.0](https://github.com/Cambridge-ICCS/FTorch/compare/v1.2.0...v2.0.0)

### Added

- Added custom operators `.allclose.` and `.isclose.` for cleaner comparison syntax in tests
  in [#606](https://github.com/Cambridge-ICCS/FTorch/issues/606)
- Added a CONTRIBUTING.md to the repository, including policy on use of generative AI,
  and a CODE_OF_CONDUCT.md in [#636](https://github.com/Cambridge-ICCS/FTorch/pull/636)
- Introduced torch_tensor_from_array_legacy interface preserving the old layout-required
  signature of torch_tensor_from_array (deprecated) in
  [#604](https://github.com/Cambridge-ICCS/FTorch/pull/604)
- Added a PyTorch, libtorch, and FTorch API equivalents reference page in [#635](https://github.com/Cambridge-ICCS/FTorch/pull/635).

### Changed

- Refactored the FTorch API to explicitly take Fortran types instead of C types and
  remove the `ftorch_int` internal type in
  [#628](https://github.com/Cambridge-ICCS/FTorch/pull/628)
- Dropped `get_` from the `torch_tensor` type-bound methods `get_rank`, `get_shape` etc.
  to match the Torch API, in [#634](https://github.com/Cambridge-ICCS/FTorch/pull/634).
  This is a breaking change.
- Refactored torch_tensor_from_array with `layout` replaced by optional `permute_dims` argument
  matching the semantics of `torch.permute()` permuting the tensor shape and strides
  in [#604](https://github.com/Cambridge-ICCS/FTorch/pull/604).
  This is a breaking change.
  Tests and examples are added and updated accordingly.
- Raised the minimum required C++ standard from C++17 to C++20, as required
  by latest PyTorch versions (2.14) in [#625](https://github.com/Cambridge-ICCS/FTorch/pull/625)
- Dropped gfortran versions 9 and 10 from CI testing and added versions 14 and 15,
  since GCC < 11 cannot satisfy the C++20 requirement of recent PyTorch in
  [#631](https://github.com/Cambridge-ICCS/FTorch/pull/631)
- Guidance around OpenMP on MacOS and building updated (along with MacOS workflow) in
  [#618](https://github.com/Cambridge-ICCS/FTorch/pull/618)
- Fortitude linting bumped to latest version (0.9.2) in
  [632](https://github.com/Cambridge-ICCS/FTorch/pull/632)

### Removed

- Removed the `ftorch_int` internal type in [#628](https://github.com/Cambridge-ICCS/FTorch/pull/628)
- Dropped `assert_isclose` and `assert_allclose` legacy versions of `isclose`
  and `allclose` in [#621](https://github.com/Cambridge-ICCS/FTorch/pull/621)

### Fixed

- Fixed internal argument order when calling the AdamW optimizer from C in
  [#628](https://github.com/Cambridge-ICCS/FTorch/pull/628)

### Patch Releases


## [1.2.0](https://github.com/Cambridge-ICCS/FTorch/releases/tag/v1.2.0) - 2026-07-21

[GitHub diff with v1.1.0](https://github.com/Cambridge-ICCS/FTorch/compare/v1.1.0...v1.2.0)

### Added

- Introduced a central, installable `pt2ts` script
  [#555](https://github.com/Cambridge-ICCS/FTorch/pull/555)
- Added a worked example for training in Fortran in
  [#581](https://github.com/Cambridge-ICCS/FTorch/pull/581)
- Implemented `torch_model_save` in
  [#587](https://github.com/Cambridge-ICCS/FTorch/pull/587)
- Ability to build only integration or unit tests as desired using CMake options in
  [#584](https://github.com/Cambridge-ICCS/FTorch/pull/584)
- MSE loss function implemented in
  [#591](https://github.com/Cambridge-ICCS/FTorch/pull/591)
- Cross entropy loss function implemented in
  [#593](https://github.com/Cambridge-ICCS/FTorch/pull/593)
- Added Flang CI workflow in
  [#595](https://github.com/Cambridge-ICCS/FTorch/pull/595)
- Added check for consistent device indices when applying overloaded operators in
  [#614](https://github.com/Cambridge-ICCS/FTorch/pull/614)


### Changed

- Renamed `utils` as `ftorch_utils` and made it a proper Python module
  [#555](https://github.com/Cambridge-ICCS/FTorch/pull/555)
- Changed process for saving TorchScript models
  [#555](https://github.com/Cambridge-ICCS/FTorch/pull/555)
- Extended `pt2ts` to account for pre-trained torchvision models, weights, and
  precision
  [#565](https://github.com/Cambridge-ICCS/FTorch/pull/565)
- Provide worked example and documentation on differentiating through calls to
  `torch_model_forward`.
  [#486](https://github.com/Cambridge-ICCS/FTorch/pull/486)
- Optimizer functionality added to FTorch.
  A new module ftorch_optim added which contains implementations of SGD, Adam, and AdamW
  as well as core optimizer methods.
  A new worked example training a single tensor as part of a loop is included, as are
  comprehensive unit tests and detailed documentation.
  [#320](https://github.com/Cambridge-ICCS/FTorch/pull/320)
- Example numbering updated to double digits to incorporate example 10.
  [#320](https://github.com/Cambridge-ICCS/FTorch/pull/320)
- Updated CI workflows to use pFUnit 4.18.2 in
  [#595](https://github.com/Cambridge-ICCS/FTorch/pull/595)

### Removed

- Removed `pt2ts.py` scripts from `utils` and all examples
  [#555](https://github.com/Cambridge-ICCS/FTorch/pull/555)

### Fixed

- Fixed CI workflows for gfortran versions 9 and 10 in
  [#603](https://github.com/Cambridge-ICCS/FTorch/pull/603)

### Patch Releases


## [1.1.0](https://github.com/Cambridge-ICCS/FTorch/releases/tag/v1.1.0) - 2026-02-26

[GitHub diff with v1.0.0](https://github.com/Cambridge-ICCS/FTorch/compare/v1.0.0...v1.1.0)

### Added

- Add unit testing for the Torch Model with multiple input/output tensors and batching
  capabilities. [#559](https://github.com/Cambridge-ICCS/FTorch/pull/559)
- Add documentation for release preparation of FTorch. [#552](https://github.com/Cambridge-ICCS/FTorch/pull/552)
- Add documentation on FTorch's unit testing approach. [#489](https://github.com/Cambridge-ICCS/FTorch/pull/489)
- Batching in FTorch documented, including a new worked example, in
  [#500](https://github.com/Cambridge-ICCS/FTorch/pull/500).
- Add subroutine for printing parameters associated with a Torch Model
  [#488](https://github.com/Cambridge-ICCS/FTorch/pull/488)
- Add unit testing for the Torch Model API [#496](https://github.com/Cambridge-ICCS/FTorch/pull/496)
- Provide support for using FTorch with pkg-config. [#464](https://github.com/Cambridge-ICCS/FTorch/pull/464)
- Support building FTorch as a static library. [#448](https://github.com/Cambridge-ICCS/FTorch/pull/448)
- Intel-ifx and Intel-ifort CI and GCC v9-13 CI. Intel CI builds OpenMPI from source to accomodate MPI integration tests [#438](https://github.com/Cambridge-ICCS/FTorch/pull/438)
- Expose tensor strides via `get_stride` method [#416](https://github.com/Cambridge-ICCS/FTorch/pull/416)
- Remove `UNIX` preprocessor variable that selected the  right C-integer type for 64bit int. Use `int64_t` instead [#416](https://github.com/Cambridge-ICCS/FTorch/pull/416)
- A new cmake option `MULTI_GPU` to control the build of multi GPU integration tests in [#410](https://github.com/Cambridge-ICCS/FTorch/pull/410)
- Support for AMD GPU backends (HIP) provided in
  [#385](https://github.com/Cambridge-ICCS/FTorch/pull/385) and
  [#388](https://github.com/Cambridge-ICCS/FTorch/pull/388).
- `requires_grad` property hooked up to `torch_tensor` in [#288](https://github.com/Cambridge-ICCS/FTorch/pull/288)
- MPI example added in [#270](https://github.com/Cambridge-ICCS/FTorch/pull/270)
- Changelog file and guidance for versioning added in [#313](https://github.com/Cambridge-ICCS/FTorch/pull/313)
- A new tensor manipulation demo was introduced in [#291](https://github.com/Cambridge-ICCS/FTorch/pull/291).
- Backpropagation implemented with `torch_tensor_backward` and
  `torch_tensor_get_gradient` in [#286](https://github.com/Cambridge-ICCS/FTorch/pull/286)
- Zeroing of gradients associated with a tensor implemented in
  [#341](https://github.com/Cambridge-ICCS/FTorch/pull/341).
- Exposed `retain_graph` argument for `torch_tensor_backward` in
  [#342](https://github.com/Cambridge-ICCS/FTorch/pull/342).
- Implemented `torch_tensor_zero` and class method alias in
  [#338](https://github.com/Cambridge-ICCS/FTorch/pull/338).
- Provided interface for `torch_tensor_from_array` with default layout in
  [#348](https://github.com/Cambridge-ICCS/FTorch/pull/348).
- Overload taking sum and mean of tensors in
  [#344](https://github.com/Cambridge-ICCS/FTorch/pull/344).

### Changed

- Modified `torch_tensor_backward` so that it can accept a custom external
  gradient tensor as its second argument. The current API is broken slightly
  because the original signature (with assumed unit external gradient) now only
  works if the first argument is a 1-dimensional tensor with a single entry,
  i.e., a scalar. However, this does move FTorch's API to be in line with that
  of (Py)Torch.
- Improve FTorch's modularisation under the hood by breaking single Fortran file down into submodules in [#508](https://github.com/Cambridge-ICCS/FTorch/pull/508)
- Example numbers were bumped to account for new worked examples in
  [#291](https://github.com/Cambridge-ICCS/FTorch/pull/291) and
  [#500](https://github.com/Cambridge-ICCS/FTorch/pull/500).
- Bump the minimum CMake version from 3.15 to 3.18, for consistency with what's
  used in PyTorch. [#491](https://github.com/Cambridge-ICCS/FTorch/pull/491)
- Significant overhaul of the online FORD documentation and reduction of content in the README
  in [#459](https://github.com/Cambridge-ICCS/FTorch/pull/459)
- Intel CI now uses Intel oneAPI MPI instead of OpenMPI built with Intel compilers [#449](https://github.com/Cambridge-ICCS/FTorch/pull/449)
- FTorch library (`libftorch.so`) produced by cmake installation now has `RUNPATH` that contains path to Torch library directory. Downstream targets linking against FTorch can now find the Torch dependency automatically and will compile successfully [#437](https://github.com/Cambridge-ICCS/FTorch/pull/437).
- In all `CMakeLists.txt` where `find_package(FTorch)` was present, now using `REQUIRE` if not building tests to stop the cmake configuation process early for users who only wish to build examples in [#434](https://github.com/Cambridge-ICCS/FTorch/pull/434)
- fortitude dependency version increased to 0.7.0
- Examples reordered to be more logical in [#317](https://github.com/Cambridge-ICCS/FTorch/pull/317)
- scalar multiplication/division of tensors reworked to require the scalar to first be mapped to a `torch_tensor` in [#289](https://github.com/Cambridge-ICCS/FTorch/pull/289)
- The unit tests for constructing and destroying tensors were separated out in
  [#319](https://github.com/Cambridge-ICCS/FTorch/pull/319)
- Use interface for `torch_tensor_from_array` with default layout in tests and
  examples in [#348](https://github.com/Cambridge-ICCS/FTorch/pull/348).
- Error handling in `ctorch.cpp` improved in [#347](https://github.com/Cambridge-ICCS/FTorch/pull/347).

### Removed

- `torch_tensor_array_delete` was removed in favour of using elemental
  `torch_tensor_delete` instead in [#545](https://github.com/Cambridge-ICCS/FTorch/pull/545).
  Users should be using the `torch_delete` interface so not be impacted and thus this
  is not considered a breaking change.

### Fixed

- Finalizer for `torch_tensor`s (`torch_tensor_delete`) was made elemental in
  [#545](https://github.com/Cambridge-ICCS/FTorch/pull/545). This fixes a possible
  issue whereby users could experience a memory leak if not explicitly deleting arrays
  of tensors. Now, being elemental, the finalizer will get called on both single tensors
  and arrays of tensors when they go out of scope. As such `torch_tensor_array_delete`
  was removed (use `torch_tensor_delete` instead).
- Make input array for `torch_tensor_from_array` have the `pointer, contiguous`
  properties rather than `target`
  [#530](https://github.com/Cambridge-ICCS/FTorch/pull/530). This change
  technically breaks the API because it becomes no longer possible to pass
  temporary Fortran arrays to the second argument of `torch_tensor_from_array`.
  However, that was a bug rather than a feature, so any workflow crashes due to
  this change will provide the user with information on how to remove the error.

### Patch Releases


## [1.0.0](https://github.com/Cambridge-ICCS/FTorch/releases/tag/v1.0.0) - 2025-03-05

### Added

- First release of FTorch accompanying pulication in JOSS
- MIT License
- Notable features of the library include:
  - Representation of Torch tensors and models in Fortran
  - Ability to run inference of Torch models from Fortran
  - Early implementation of autograd features for Torch tensors in Fortran
- Comprehensive examples suite showcasing usage
- Testing suites:
  - Unit, using [pFUnit](https://github.com/Goddard-Fortran-Ecosystem/pFUnit)
  - Integration, based on examples
- Code quality and static analysis checks
- Documentation:
  - README.md and associated files in repository
  - Online API and comprehensive docs build using [FORD](https://forddocs.readthedocs.io/)

### Added
- Implemented L1 loss function in [#646](https://github.com/Cambridge-ICCS/FTorch/pull/646)
