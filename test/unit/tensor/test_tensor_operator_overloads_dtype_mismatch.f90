!| Checks that FTorch's overloaded operators raise an error when given tensors
!  with different data types.
!
!  The operators stop the program on a mismatch, which pFUnit cannot catch, so
!  this is a standalone program run by CTest once per operator. The operator to
!  apply is given as the first command line argument and CTest checks that the
!  expected error message is printed.
!
!  * License
!    FTorch is released under an MIT license.
!    See the [LICENSE](https://github.com/Cambridge-ICCS/FTorch/blob/main/LICENSE)
!    file for details.
program test_tensor_operator_overloads_dtype_mismatch
  use ftorch_devices, only: torch_kCPU
  use ftorch_tensor, only: assignment(=), operator(+), operator(-), operator(*), &
                           operator(/), torch_tensor, torch_tensor_from_array
  use, intrinsic :: iso_fortran_env, only: real32, real64

  implicit none

  real(kind=real32), dimension(2,3), target :: data_sp
  real(kind=real64), dimension(2,3), target :: data_dp
  type(torch_tensor) :: tensor_sp, tensor_dp, output
  character(len=16) :: operation

  call get_command_argument(1, operation)

  data_sp(:,:) = 1.0_real32
  data_dp(:,:) = 2.0_real64
  call torch_tensor_from_array(tensor_sp, data_sp, torch_kCPU)
  call torch_tensor_from_array(tensor_dp, data_dp, torch_kCPU)

  select case (trim(operation))
  case ("assign")
    ! Construct the output with float32 so that the assignment copies into it
    output = tensor_sp
    output = tensor_dp
  case ("add")
    output = tensor_sp + tensor_dp
  case ("subtract")
    output = tensor_sp - tensor_dp
  case ("multiply")
    output = tensor_sp * tensor_dp
  case ("divide")
    output = tensor_sp / tensor_dp
  case default
    write(*,*) "Error :: unsupported operation: ", trim(operation)
    stop 2
  end select

  ! Only reached if no error was raised
  write(*,*) "No error raised for operation: ", trim(operation)

end program test_tensor_operator_overloads_dtype_mismatch
