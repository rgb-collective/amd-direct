//! Reference path: Kyty's own SPIR-V translation of a guest program, run through Vulkan (RADV)
//! on the same Raphael iGPU. Only the AMD device is ever opened; main() points the loader at
//! the RADV ICD alone so the NVIDIA driver is not even loaded.

use ash::vk;
use std::time::{Duration, Instant};

pub struct Output {
    pub data: Vec<Vec<u32>>,
    pub gpu_time: Duration,
}

/// Storage buffers at set 0 binding 0, elements 0..n (Kyty binds an array), pre-filled with
/// `inits`; `push` as push constants; `groups` workgroups. Returns the buffers after the dispatch.
pub fn run(spirv: &[u32], inits: &[&[u32]], push: &[u32], groups: [u32; 3]) -> Result<Output, String> {
    let e = |r: vk::Result| format!("vulkan: {r:?}");
    unsafe {
        let entry = ash::Entry::load().map_err(|x| x.to_string())?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).map_err(e)?;
        let pd = instance
            .enumerate_physical_devices()
            .map_err(e)?
            .into_iter()
            .find(|&p| {
                let pr = instance.get_physical_device_properties(p);
                pr.vendor_id == 0x1002 && pr.device_id == 0x164E
            })
            .ok_or("RADV did not expose the Raphael iGPU")?;
        let qf = instance
            .get_physical_device_queue_family_properties(pd)
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .unwrap() as u32;
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio)];
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut feats = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut f13);
        instance.get_physical_device_features2(pd, &mut feats);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut feats = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut f13);
        instance.get_physical_device_features2(pd, &mut feats);
        let dev = instance
            .create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qci).push_next(&mut feats), None)
            .map_err(e)?;
        let queue = dev.get_device_queue(qf, 0);

        let mp = instance.get_physical_device_memory_properties(pd);
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mut bufs = Vec::new();
        for init in inits {
            let size = (init.len() * 4) as u64;
            let buf = dev
                .create_buffer(&vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::STORAGE_BUFFER), None)
                .map_err(e)?;
            let req = dev.get_buffer_memory_requirements(buf);
            let mt = (0..mp.memory_type_count)
                .find(|&i| req.memory_type_bits & (1 << i) != 0 && mp.memory_types[i as usize].property_flags.contains(want))
                .ok_or("no host-visible memory")?;
            let mem = dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None).map_err(e)?;
            dev.bind_buffer_memory(buf, mem, 0).map_err(e)?;
            let ptr = dev.map_memory(mem, 0, size, vk::MemoryMapFlags::empty()).map_err(e)? as *mut u32;
            std::ptr::copy_nonoverlapping(init.as_ptr(), ptr, init.len());
            bufs.push((buf, ptr, init.len()));
        }
        let n = inits.len() as u32;

        let bind = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(n)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let dsl = dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bind), None).map_err(e)?;
        let pcr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(128)];
        let dsls = [dsl];
        let layout = dev
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None)
            .map_err(e)?;
        let module = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None).map_err(e)?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let pipe = dev
            .create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None)
            .map_err(|(_, r)| e(r))?[0];
        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(n)];
        let pool = dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(e)?;
        let set = dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&dsls)).map_err(e)?[0];
        let bi: Vec<_> = bufs.iter().map(|b| vk::DescriptorBufferInfo::default().buffer(b.0).range(vk::WHOLE_SIZE)).collect();
        dev.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi)],
            &[],
        );

        let qp = dev
            .create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None)
            .map_err(e)?;
        let cp = dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qf), None).map_err(e)?;
        let cb = dev
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).command_buffer_count(1))
            .map_err(e)?[0];
        dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).map_err(e)?;
        dev.cmd_reset_query_pool(cb, qp, 0, 2);
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
        let mut pc = [0u32; 32];
        pc[..push.len()].copy_from_slice(push);
        let pcb: Vec<u8> = pc.iter().flat_map(|w| w.to_le_bytes()).collect();
        dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pcb);
        dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
        dev.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
        dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1);
        let barrier = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
        dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &barrier, &[], &[]);
        dev.end_command_buffer(cb).map_err(e)?;
        let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).map_err(e)?;
        let cbs = [cb];
        dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).map_err(e)?;
        let start = Instant::now();
        dev.wait_for_fences(&[fence], true, 2_000_000_000).map_err(e)?;
        let _ = start;
        let mut ts = [0u64; 2];
        dev.get_query_pool_results(qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).map_err(e)?;
        let period = instance.get_physical_device_properties(pd).limits.timestamp_period as f64;
        let gpu_time = Duration::from_nanos(((ts[1] - ts[0]) as f64 * period) as u64);
        let data = bufs.iter().map(|&(_, ptr, len)| std::slice::from_raw_parts(ptr, len).to_vec()).collect();
        dev.device_wait_idle().ok();
        dev.destroy_device(None);
        instance.destroy_instance(None);
        Ok(Output { data, gpu_time })
    }
}
