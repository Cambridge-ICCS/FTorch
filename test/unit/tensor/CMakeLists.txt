# Torch Tensor API on CPU
add_pfunit_ctest(unittest_tensor_constructors_destructors
                 TEST_SOURCES unittest_tensor_constructors_destructors.pf
                 LINK_LIBRARIES FTorch::ftorch)
add_pfunit_ctest(unittest_tensor_interrogation
                 TEST_SOURCES unittest_tensor_interrogation.pf
                 LINK_LIBRARIES FTorch::ftorch)
add_pfunit_ctest(unittest_tensor_manipulation
                 TEST_SOURCES unittest_tensor_manipulation.pf
                 LINK_LIBRARIES FTorch::ftorch)
add_pfunit_ctest(unittest_operator_overloads
                 TEST_SOURCES unittest_tensor_operator_overloads.pf
                 LINK_LIBRARIES FTorch::ftorch)
add_pfunit_ctest(unittest_operators
                 TEST_SOURCES unittest_tensor_operators.pf
                 LINK_LIBRARIES FTorch::ftorch)
add_pfunit_ctest(unittest_operators_autograd
                 TEST_SOURCES unittest_tensor_operators_autograd.pf
                 LINK_LIBRARIES FTorch::ftorch)
add_pfunit_ctest(unittest_operator_overloads_autograd
                 TEST_SOURCES unittest_tensor_operator_overloads_autograd.pf
                 LINK_LIBRARIES FTorch::ftorch)
add_pfunit_ctest(unittest_tensor_autograd
                 TEST_SOURCES unittest_tensor_autograd.pf
                 LINK_LIBRARIES FTorch::ftorch)

# Unit tests on CUDA or HIP devices
if("${GPU_DEVICE}" STREQUAL "CUDA" OR "${GPU_DEVICE}" STREQUAL "HIP")
  if("${GPU_DEVICE}" STREQUAL "CUDA")
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
      enable_language(CUDA)
    else()
      message(ERROR "No CUDA support")
    endif()
  endif()
  if("${GPU_DEVICE}" STREQUAL "HIP")
    check_language(HIP)
    if(CMAKE_HIP_COMPILER)
      enable_language(HIP)
    else()
      message(WARNING "No HIP support")
    endif()
  endif()
  add_pfunit_ctest(unittest_tensor_constructors_destructors_cuda
                  TEST_SOURCES unittest_tensor_constructors_destructors_cuda.pf
                  LINK_LIBRARIES FTorch::ftorch)
  add_pfunit_ctest(unittest_tensor_interrogation_cuda
                   TEST_SOURCES unittest_tensor_interrogation_cuda.pf
                   LINK_LIBRARIES FTorch::ftorch)
  add_pfunit_ctest(unittest_tensor_manipulation_cuda
                   TEST_SOURCES unittest_tensor_manipulation_cuda.pf
                   LINK_LIBRARIES FTorch::ftorch)
endif()

# Overloaded operators stop the program when given tensors with different data
# types, which pFUnit cannot catch, so check the error message from a standalone
# program instead
add_executable(test_tensor_operator_overloads_dtype_mismatch
               test_tensor_operator_overloads_dtype_mismatch.f90)
target_link_libraries(test_tensor_operator_overloads_dtype_mismatch
                      PRIVATE FTorch::ftorch)
foreach(operation assign add subtract multiply divide)
  add_test(NAME unittest_operator_overloads_dtype_mismatch_${operation}
           COMMAND test_tensor_operator_overloads_dtype_mismatch ${operation})
  set_tests_properties(
    unittest_operator_overloads_dtype_mismatch_${operation}
    PROPERTIES PASS_REGULAR_EXPRESSION
               "Error :: cannot ${operation} tensors with different data types")
endforeach()
