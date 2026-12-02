use candle_core::{Device, Tensor};

fn main() -> candle_core::Result<()> {
    let dev = Device::cuda_if_available(0)?;
    println!("device: {:?}, cuda: {}", dev, dev.is_cuda());

    let a = Tensor::randn(0f64, 1f64, (128, 468), &dev)?;
    let b = Tensor::randn(0f64, 1f64, (468, 1200), &dev)?;
    let c = a.matmul(&b)?;
    println!("matmul shape: {:?}", c.shape());
    println!("sum: {:.3}", c.sum_all()?.to_scalar::<f32>()?);

    Ok(())
}
