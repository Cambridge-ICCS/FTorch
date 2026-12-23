# CMake Testing

This subdirectory provides basic CMake testing utilities for the FTorch library.

## Pre-requisites

* FTorch installed as described in the main documentation
* CMake

## Tests

* `cmake/version`
  Contains a minimal downstream project that requests an installed FTorch with a
  versioned `find_package`. Configure against a freshly installed FTorch to check that
  the installed package matches the versioned request.
  To run locally against an installed FTorch:
  ```
  cmake -S test/cmake/version -B build/consumer \
        -DCMAKE_PREFIX_PATH="</path/to/ftorch/install>"
  ```
  A successful configuration reports the version found:
  `-- Found FTorch x.y.z satisfying request 'x'`.
