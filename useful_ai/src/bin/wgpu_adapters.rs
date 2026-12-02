use wgpu::{Backends, Instance, InstanceDescriptor};

fn main() {
    let instance = Instance::new(InstanceDescriptor::new_without_display_handle_from_env());
    let adapters = pollster::block_on(instance.enumerate_adapters(Backends::all()));
    for (i, adapter) in adapters.iter().enumerate() {
        let info = adapter.get_info();
        println!(
            "{i}: backend={:?} type={:?} name={:?} driver={:?}",
            info.backend, info.device_type, info.name, info.driver
        );
    }
}
