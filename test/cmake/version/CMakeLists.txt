# Basic downstream checks on an installed FTorch.
#
# Configured against an installed FTorch in the CI workflows to verify that a
# versioned find_package() request is satisfied against the installed
# FTorchConfigVersion.cmake
#
cmake_minimum_required(VERSION 3.18...3.31)
project(ftorch_versioned LANGUAGES NONE)

set(FTORCH_REQUESTED_VERSION "2" CACHE STRING
    "FTorch version requested via find_package")

find_package(FTorch ${FTORCH_REQUESTED_VERSION} REQUIRED)

message(STATUS "Found FTorch ${FTorch_VERSION} satisfying request "
               "'${FTORCH_REQUESTED_VERSION}'")
