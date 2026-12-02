use burn::prelude::*;
use burn::tensor::{DeviceKind, Distribution};

fn main() {
    let device = Device::wgpu(DeviceKind::DiscreteGpu(0)).autodiff();
    println!("device: {:?}", device);

    let a = Tensor::<2>::random([128, 468], Distribution::Default, &device).require_grad();
    let b = Tensor::<2>::random([468, 1200], Distribution::Default, &device).require_grad();
    let c = a.matmul(b);
    println!("matmul shape: {:?}", c.dims());
    println!("sum: {:.4}", c.clone().sum().into_scalar::<f32>());

    let loss = c.sum();
    let _grads = loss.backward();
    println!("backward: ok");
}
