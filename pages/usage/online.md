title: Online training
author: Joe Wallwork
date: Last Updated: June 2026

## Online Training

FTorch has supported offline training of ML models for some time (see the
[offline training user guide page](|page|/usage/offline.html) for details). We
recently extended its functionality to support online training by exposing the
backpropagation and optimization functionalities of PyTorch/LibTorch.

Below we provide a schematic of the online training workflow, which is broken
down into separate tasks below.

![schematic](|media|/usage/online.svg "Online training schematic")

To set up online training, you will need to make use of the backpropagation and
optimization functionalities of PyTorch/LibTorch, which have been exposed in
FTorch. Details of how to do this are provided in the following.

#### 1. Design the ML model in PyTorch

This task is identical to the offline case. It is done purely in Python and is
not described here. See the
[PyTorch documentation](https://pytorch.org/tutorials/beginner/introyt/modelsyt_tutorial.html)
for information on how to do this.

#### 2. pt2ts

The scripting section comes earlier in the online workflow. Having written a
model to a file with `.pt` extension, use the `pt2ts` utility to convert it to
TorchScript format. See the
[ftorch_utils README](https://github.com/Cambridge-ICCS/FTorch/blob/main/ftorch_utils/README.md)
for details on how to use the script.

#### 3. Data generation and training

In the online case, data generation and training are done in the same step,
purely in Fortran. Code modifications are made so that we can run the Fortran
model to generate training data and immediately use this training data (whilst
in memory) to train the ML model. There is not necessarily an optimization loop
in this case - one option is to take a pre-trained model and to continue
improving it using data generated online.

The training code should be set up such that the file containing the TorchScript
model that was created in step 2 is read in at the start of the Fortran program
and the modified ML model is written out to the same TorchScript file at the
end of the Fortran program. This way, the model can be trained in multiple
Fortran runs, with the same model being read.

When loading the model for training, pass `requires_grad=.true.` (and
`is_training=.true.`) to
[[ftorch_model(module):torch_model_load(subroutine)]]. The `requires_grad`
argument sets the `requires_grad` property of every parameter of the loaded
model, so with its default value of `.false.` the model parameters will not
track gradients and cannot be trained.

Upon completing the training, write the trained model out in TorchScript format
using [[ftorch_model(module):torch_model_save(subroutine)]].

See the
[training worked example](https://github.com/Cambridge-ICCS/FTorch/tree/main/examples/11_Training)
for a demonstration of how to train a PyTorch model purely in Fortran.

#### 4. Fortran model with inference

Having trained the model, suppose you now want to deploy it to run inference.
In this case, the model weights will be fixed. You will need to create
another modified version of your Fortran model that loads the trained
TorchScript model and uses FTorch syntax to set up appropriate `torch_tensor`
and `torch_model` objects and call the
[[ftorch_model(module):torch_model_forward(subroutine)]] subroutine to run the
inference. This file will be much the same as the offline training examples such
as the
[SimpleNet example](https://github.com/Cambridge-ICCS/FTorch/tree/main/examples/02_SimpleNet).

Alternatively, you could add a logical flag to your Fortran code in step 3 so
that you can turn training on or off.

### Defining as much as possible in the model

The first thing to note is that it's best to define as much as possible in the
PyTorch model before writing it to file. As well as layers, activation
functions, and loss functions, PyTorch models can also contain expressions
involving tensors, e.g., mathematical operations. If you intend to include such
expressions in your code then it is best to do this in the model definition, if
possible. This ensures that such operations are handled by LibTorch, meaning
there can be no overheads related to the coupling with Fortran.

If you have developed a custom loss function, for example, see if you can define
it in PyTorch. Some functionality for handling tensor operations has been
exposed in FTorch - as detailed below - but you will have the most functionality
available to you if you write such code into your PyTorch model.

Reasons that it might not be possible to write all of your operations into your
PyTorch model include scripting errors for certain operations and advanced
custom loss functions that involve downstream Fortran code.

### Operator overloading

Mathematical operators involving Tensors are overloaded, so that we can compute
expressions involving outputs from one or more ML models. For more information
on this, see the [tensor API](|page|/usage/tensor.html) documentation page.

Whilst it's possible to import such functionality with a bare
```fortran
use ftorch
```
statement, the best practice is to import specifically the operators that you
wish to use. Note that the assignment operator `=` has a slightly different
notation:
```fortran
use ftorch, only: assignment(=), operator(+), operator(-), operator(*), &
  operator(/), operator(**)
```

If you would like to make use of scalar multiplication or scalar division, this
can be achieved by setting the scalar as a rank-1
[[ftorch_tensor(module):torch_tensor(type)]] with a single entry. For example:
```fortran
multiplier_array(1) = 3.0_wp
call torch_tensor_from_array(multiplier, multiplier_value, torch_kCPU)
```

For a concrete example of how to compute mathematical expressions involving
Torch tensors, see the
[autograd worked example](https://github.com/Cambridge-ICCS/FTorch/tree/main/examples/09_Autograd).


### The `requires_grad` property

For Tensors that you would like to differentiate with respect to, be sure to
set the `requires_grad` optional argument to `.true.` when you construct it.


### Backpropagation

Having defined some tensors with the `requires_grad` property set to `.true.`
and computed another tensor in terms of an expression involving these, we can
compute gradients of that tensor with respect to those that it depends on. This
is achieved using the
[[ftorch_tensor(module):torch_tensor_backward(interface)]] subroutine. For
example, suppose we want to multiply two input tensors `a` and `b` to produce an
output tensor `Q`:

```fortran
call torch_tensor_from_array(a, in_data1, torch_kCPU, requires_grad=.true.)
call torch_tensor_from_array(b, in_data2, torch_kCPU, requires_grad=.true.)
call torch_tensor_from_array(Q, out_data1, torch_kCPU)

Q = a * b
```

If the output tensor `Q` is scalar (which is a common case for the output of a
neural network) then we can simply call
```
call torch_tensor_backward(Q)
```
to perform the backpropagation. This will assume that the 'external gradient'
used to scale the gradient calculation is just `1.0`.

If the output tensor `Q` is not scalar or you wish to provide an external
gradient other than `1.0`, you need to define this quantity as a
[[ftorch_tensor(module):torch_tensor(type)]] and pass it as the second argument:
```
call torch_tensor_backward(Q, external_gradient)
```
You can think of the external gradient as the direction in which we seek to
compute the derivative. This is why there is no default for non-scalar outputs:
there is no obvious choice.

Following the example code above, we can extract gradients of `Q` with respect
to `a` and/or `b`. To do this, we can use the
[[ftorch_tensor(module):torch_tensor_get_gradient(subroutine)]] subroutine. That
is, for tensors `dQda` and `dQdb`:

```fortran
call torch_tensor_from_array(dQda, out_data2, torch_kCPU)
call torch_tensor_get_gradient(dQda, a)

call torch_tensor_from_array(dQdb, out_data3, torch_kCPU)
call torch_tensor_get_gradient(dQdb, b)
```

#### `retain_graph` argument

If you wish to call the backpropagation operator multiple times then you may
need to make use of the `retain_graph` argument for
[[ftorch_tensor(module):torch_tensor_backward(interface)]]. This argument
accepts logical values and defaults to `.false.`, for consistency with PyTorch
and LibTorch. According to the
[PyTorch docs](https://pytorch.org/docs/stable/generated/torch.Tensor.backward.html),
`retain_graph=.true.` will not be needed in most cases, but it's useful to have
for the cases where it is.

#### Zeroing gradients

Having computed gradients of one tensor with respect to its dependencies,
suppose you wish to compute gradients of another tensor. Since the gradient
values associated with each dependency are accumulated, you should zero the
gradients before computing the next gradient. This can be achieved using the
[[ftorch_tensor(module):torch_tensor_zero_grad(subroutine)]] subroutine.

Following the example code above:

```fortran
Q = a * b
P = a + b

call torch_tensor_backward(Q)

! ...

call torch_tensor_zero_grad(a)
call torch_tensor_zero_grad(b)

call torch_tensor_backward(P, retain_graph=.true.)

! ...
```

#### Extracting gradients

Note that [[ftorch_tensor(module):torch_tensor_get_gradient(subroutine)]] must
be called after every call to
[[ftorch_tensor(module):torch_tensor_backward(interface)]] or
[[ftorch_tensor(module):torch_tensor_zero_grad(subroutine)]], even if the
gradient for the same tensor is being extracted into the same array. This is due
to the way that pointers are handled on the C++ side.


### Optimization

FTorch now supports running optimizers. That is, it's possible to do training in
Fortran as well as in Python.
A summary is provided here, with more detailed information available on the
[Optimizers API](|page|/usage/optimizers.html) page.

To make use of optimizers in FTorch, you need the `torch_optim` derived type.
This has two member subroutines as follows:

* `torch_optim%zero_grad` ([[ftorch_optim(module):torch_optim_zero_grad(subroutine)]]),
  which zeroes all tensors associated with the
  optimizer. This should be called at the beginning of every step of the
  optimization loop.
* `torch_optim%step` ([[ftorch_optim(module):torch_optim_step(subroutine)]]),
  which takes an iteration of the optimization method.

The [optimizer worked example](https://github.com/Cambridge-ICCS/FTorch/tree/main/examples/10_Optimizers)
is probably the best place to get started to see how to use the functionality.


### Loss functions

A subset of the loss function classes defined in PyTorch/LibTorch have been
exposed in FTorch. Currently, this includes the
[[ftorch_loss(module):torch_loss_mse(subroutine)]] subroutine for the
mean-square-error (MSE), the
[[ftorch_loss(module):torch_loss_l1(subroutine)]] subroutine for the
mean absolute error (L1/MAE), and the
[[ftorch_loss(module):torch_loss_cross_entropy(subroutine)]] subroutine for the
Cross-Entropy loss, the latter of which is designed for classification problems.

See the [optimizer worked example](https://github.com/Cambridge-ICCS/FTorch/tree/main/examples/10_Optimizers)
for an example of how to use [[ftorch_loss(module):torch_loss_mse(subroutine)]]
to define a MSE loss function.
