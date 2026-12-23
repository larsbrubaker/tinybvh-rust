// The AGG shell owns the device. Compute jobs share its queue and never block
// the browser's event loop waiting for a mapped buffer.
use bytemuck::cast_slice;
use std::{
    collections::HashMap,
    sync::{mpsc, Arc},
};
use tinybvh_demo::{dragon::Dragons, hair::HairView, Viewer};
use wgpu::{util::DeviceExt, Buffer, BufferUsages as Usage, Device, Queue};
const BATCH: &str = include_str!("../../batch.wgsl");
const MATH: &str = include_str!("../../math.wgsl");
const HAIR: &str = include_str!("../../hair.wgsl");
const DRAGON: &str = include_str!("../../dragon.wgsl");
#[derive(Clone)]
pub struct Gpu {
    pub device: Arc<Device>,
    pub queue: Arc<Queue>,
}
pub struct Readback {
    buffer: Buffer,
    rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}
impl Readback {
    pub fn poll(&self, gpu: &Gpu) -> Option<Result<Vec<u32>, String>> {
        if let Err(e) = gpu.device.poll(wgpu::PollType::Poll) {
            return Some(Err(e.to_string()));
        }
        match self.rx.try_recv() {
            Ok(Ok(())) => {
                let bytes = self.buffer.slice(..).get_mapped_range();
                Some(Ok(cast_slice(&bytes).to_vec()))
            }
            Ok(Err(e)) => Some(Err(e.to_string())),
            Err(mpsc::TryRecvError::Disconnected) => Some(Err("GPU disconnected".into())),
            _ => None,
        }
    }
}
pub struct Compute {
    gpu: Gpu,
    module: wgpu::ShaderModule,
    buffers: HashMap<u32, Buffer>,
    pipes: HashMap<&'static str, wgpu::ComputePipeline>,
}
impl Compute {
    fn new(gpu: &Gpu, source: String) -> Self {
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("TinyBVH"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        Self {
            gpu: gpu.clone(),
            module,
            buffers: HashMap::new(),
            pipes: HashMap::new(),
        }
    }
    fn upload(&mut self, id: u32, bytes: &[u8]) {
        self.buffers.insert(
            id,
            self.gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytes,
                    usage: Usage::STORAGE | Usage::COPY_SRC,
                }),
        );
    }
    fn reserve(&mut self, id: u32, size: u64) {
        self.buffers.insert(
            id,
            self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
                mapped_at_creation: false,
            }),
        );
    }
    fn uniform(&mut self, id: u32, words: &[u32]) {
        self.buffers.insert(
            id,
            self.gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: cast_slice(words),
                    usage: Usage::UNIFORM,
                }),
        );
    }
    fn pipe(&mut self, name: &'static str, constants: &[(&str, f64)]) {
        let pipe = self
            .gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &self.module,
                entry_point: Some(name),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    ..Default::default()
                },
                cache: None,
            });
        self.pipes.insert(name, pipe);
    }
    fn run(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        name: &str,
        bindings: &[u32],
        x: u32,
        y: u32,
    ) {
        let pipe = &self.pipes[name];
        let entries: Vec<_> = bindings
            .iter()
            .map(|&binding| wgpu::BindGroupEntry {
                binding,
                resource: self.buffers[&binding].as_entire_binding(),
            })
            .collect();
        let group = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.get_bind_group_layout(0),
                entries: &entries,
            });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }
    fn encoder(&self) -> wgpu::CommandEncoder {
        self.gpu.device.create_command_encoder(&Default::default())
    }
    fn read(&self, mut encoder: wgpu::CommandEncoder, id: u32) -> Readback {
        let src = &self.buffers[&id];
        let size = src.size();
        let buffer = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: Usage::MAP_READ | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(src, 0, &buffer, 0, size);
        self.gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        Readback { buffer, rx }
    }
    pub fn batch(gpu: &Gpu, v: &Viewer, id: &str) -> (Readback, Vec<u32>) {
        let mut job = Self::new(gpu, BATCH.into());
        let wide = id.starts_with("cw_");
        let transform = id == "cw_transform";
        let batch = v.batch(wide, transform);
        let rays = batch.input();
        job.upload(2, cast_slice(&rays));
        let mut encoder = job.encoder();
        let (name, bindings): (&str, &[u32]) = if id == "minimal_amd" {
            job.upload(3, cast_slice(&v.amd_nodes()));
            ("batch_box32", &[3, 2])
        } else if wide {
            job.upload(4, &batch.nodes());
            job.upload(5, &batch.vertices());
            ("batch_wide", &[4, 5, 2])
        } else {
            job.upload(0, &batch.nodes());
            job.upload(1, &batch.vertices());
            ("batch_nearest", &[0, 1, 2])
        };
        job.pipe(name, if transform { &[("stride", 4.)] } else { &[] });
        job.run(
            &mut encoder,
            name,
            bindings,
            (rays.len() as u32).div_ceil(1024),
            1,
        );
        (job.read(encoder, 2), batch.reference())
    }
    pub fn hair(gpu: &Gpu, s: &HairView) -> Self {
        let mut j = Self::new(gpu, [BATCH, MATH, HAIR].join("\n"));
        j.pipe("traceHair", &[("portableFma", 1.), ("intervalShift", 13.)]);
        j.upload(0, &s.tree());
        j.upload(6, cast_slice(&s.order()));
        j.upload(7, cast_slice(&s.ranges()));
        j.upload(8, cast_slice(&s.curves()));
        j.upload(14, &s.reciprocal_table());
        j.reserve(10, 1280 * 720 * 4);
        j
    }
    pub fn trace(&mut self, s: &HairView) -> Readback {
        let mut params = [0u32; 24];
        params[..20].copy_from_slice(cast_slice(&s.camera()));
        params[20..22].copy_from_slice(&[1280, 720]);
        self.uniform(9, &params);
        let mut e = self.encoder();
        self.run(&mut e, "traceHair", &[0, 6, 7, 8, 9, 10, 14], 160, 90);
        self.read(e, 10)
    }
    pub fn dragons(gpu: &Gpu, s: &Dragons, mesh: &[u8], noise: &[u8]) -> Self {
        let mut j = Self::new(gpu, [BATCH, MATH, DRAGON].join("\n"));
        for name in [
            "checkGrid",
            "generatePaths",
            "extendPaths",
            "shadePaths",
            "connectPaths",
        ] {
            let mut constants = vec![("portableFma", 1.)];
            if matches!(name, "extendPaths" | "connectPaths") {
                constants.push(("openCl", 1.));
            }
            j.pipe(name, &constants);
        }
        j.upload(0, &s.top());
        j.upload(4, cast_slice(&s.wide()));
        j.upload(5, cast_slice(&s.triangles()));
        j.upload(6, cast_slice(&s.indices()));
        j.upload(7, &s.placements());
        j.upload(8, &mesh[4..]);
        j.upload(9, noise);
        j.upload(
            14,
            &[
                include_bytes!("../../../examples/gpu2/m5-rsqrt.bin").as_slice(),
                include_bytes!("../../../examples/gpu2/m5-sine.bin").as_slice(),
            ]
            .concat(),
        );
        j.reserve(10, 1280 * 720 * 16);
        j.reserve(12, 1280 * 64 * 64);
        j.reserve(13, 1280 * 64 * 3 * 48);
        j
    }
    pub fn check(&mut self, s: &Dragons) -> Readback {
        let probes = s.probes();
        self.upload(2, cast_slice(&probes));
        let mut e = self.encoder();
        self.run(
            &mut e,
            "checkGrid",
            &[0, 4, 5, 6, 7, 2],
            (probes.len() as u32).div_ceil(1024),
            1,
        );
        self.read(e, 2)
    }
    pub fn sample(&mut self, s: &Dragons, tick: u32) -> Readback {
        let mut params = [0u32; 20];
        params[..16].copy_from_slice(cast_slice(&s.camera()));
        params[16..19].copy_from_slice(&[1280, 720, tick - 1]);
        let mut e = self.encoder();
        if tick == 1 {
            e.clear_buffer(&self.buffers[&10], 0, None);
        }
        for row in (0..720u32).step_by(64) {
            params[19] = row;
            self.uniform(11, &params);
            let y = (720 - row).min(64).div_ceil(8);
            e.clear_buffer(&self.buffers[&13], 0, None);
            self.run(&mut e, "generatePaths", &[11, 12, 14], 160, y);
            for _ in 0..3 {
                self.run(&mut e, "extendPaths", &[0, 4, 5, 6, 7, 11, 12], 160, y);
                self.run(&mut e, "shadePaths", &[7, 8, 9, 10, 11, 12, 13, 14], 160, y);
            }
            self.run(&mut e, "connectPaths", &[0, 4, 5, 6, 7, 10, 11, 13], 160, y);
        }
        self.read(e, 10)
    }
}

/// A descriptor-based TLAS batch on the explorer's native or browser WebGPU device.
/// Keep the device alive while a mapped readback is pending.
pub struct MixedQuery {
    gpu: Gpu,
    job: Readback,
}

impl MixedQuery {
    /// Submit trusted TinyBVH buffers in this order: TLAS nodes, instance order,
    /// instances, BLAS descriptors, binary nodes, indices, ordered vertices,
    /// compressed nodes, precomputed triangles, opacity maps, rays.
    /// Each ray uses three float4 rows: origin and closest limit, direction and
    /// shadow limit, then reciprocal direction and an unused word.
    pub fn submit(
        device: Arc<Device>,
        queue: Arc<Queue>,
        buffers: [Vec<u8>; 11],
    ) -> Result<Self, String> {
        Self::submit_with_format(device, queue, buffers, true)
    }

    /// Like [`Self::submit`], with one encoding for all compressed trees.
    /// Pass false for two edges and a vertex (three float4 rows per triangle).
    /// In both modes tri8Offset counts groups of four rows, as in traverse_tlas.cl.
    pub fn submit_with_format(
        device: Arc<Device>,
        queue: Arc<Queue>,
        buffers: [Vec<u8>; 11],
        precomputed: bool,
    ) -> Result<Self, String> {
        let data = tinybvh_demo::mixed::pack_with_format(buffers, precomputed)
            .ok_or("invalid mixed scene buffers")?;
        let stride = if precomputed { 4. } else { 3. };
        let limits = device.limits();
        let groups = (data[2].len() / 64).div_ceil(64) as u32;
        if groups > limits.max_compute_workgroups_per_dimension
            || data.iter().any(|b| {
                b.len() as u64 > limits.max_buffer_size
                    || b.len() as u64 > limits.max_storage_buffer_binding_size
            })
        {
            return Err("mixed scene exceeds WebGPU device limits".into());
        }
        let gpu = Gpu { device, queue };
        let mut compute = Compute::new(
            &gpu,
            [BATCH, MATH, DRAGON, include_str!("../../mixed.wgsl")].join("\n"),
        );
        for (id, bytes) in data.iter().enumerate() {
            compute.upload(id as u32, bytes);
        }
        compute.pipe(
            "checkMixed",
            &[("stride", stride), ("openCl", 1.), ("portableFma", 1.)],
        );
        let mut encoder = compute.encoder();
        compute.run(
            &mut encoder,
            "checkMixed",
            &[0, 1, 2, 3, 4, 5, 6, 7],
            groups,
            1,
        );
        Ok(Self {
            gpu,
            job: compute.read(encoder, 2),
        })
    }

    /// Poll until ready and consume the result once. Each record contains the
    /// distance and barycentric bits, packed ID, shadow flag and traversal cost.
    pub fn poll(&self) -> Option<Result<Vec<[u32; 6]>, String>> {
        Some(self.job.poll(&self.gpu)?.and_then(|words| {
            tinybvh_demo::mixed::unpack(cast_slice(&words))
                .ok_or_else(|| "short mixed readback".into())
        }))
    }
}
