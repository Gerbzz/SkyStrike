//! Small local binary prototype classifier. No user pixels are persisted.
//! Train the prototype bank from jittered procedural shapes. Score packed
//! 16x16 patches by Hamming distance, in one GPU dispatch or on the CPU.
use image::RgbImage;
use std::{collections::VecDeque, time::Duration};
use wgpu::{self as g, util::DeviceExt};
const N: usize = 8;
const K: usize = 6;
const MAX: usize = 48;
type Patch = [u32; N];
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Color {
    Red,
    Green,
    Blue,
    Yellow,
    Purple,
}
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Shape {
    Circle,
    Square,
    Diamond,
    Target,
}
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Query {
    pub color: Color,
    pub shape: Shape,
    pub click: bool,
}
impl Query {
    pub fn parse(text: &str) -> Option<Self> {
        let t = text
            .trim()
            .trim_end_matches(['.', '!', '?'])
            .to_ascii_lowercase();
        let (click, noun) = [
            "point at ",
            "point to ",
            "highlight ",
            "find ",
            "click ",
            "click on ",
        ]
        .iter()
        .rev()
        .find_map(|p| t.strip_prefix(p).map(|s| (p.starts_with("click"), s)))?;
        let (c, s) = noun.strip_prefix("the ").unwrap_or(noun).split_once(' ')?;
        Some(Self {
            color: match c {
                "blue" => Color::Blue,
                "green" => Color::Green,
                "yellow" => Color::Yellow,
                "red" => Color::Red,
                "purple" => Color::Purple,
                _ => return None,
            },
            shape: match s {
                "circle" | "dot" => Shape::Circle,
                "square" => Shape::Square,
                "diamond" => Shape::Diamond,
                "target" => Shape::Target,
                _ => return None,
            },
            click,
        })
    }
}
fn patch(test: impl Fn(u32, u32) -> bool) -> Patch {
    let mut a = [0; N];
    for i in 0..256u32 {
        if test(i % 16, i / 16) {
            a[i as usize / 32] |= 1 << (i % 32)
        }
    }
    a
}
fn bank() -> [Patch; K] {
    std::array::from_fn(|class| {
        patch(|x, y| {
            let x = x as i32 * 2 - 15;
            let y = y as i32 * 2 - 15;
            let votes = (-1..=1)
                .flat_map(|dx| (-1..=1).map(move |dy| (x + dx, y + dy)))
                .filter(|(x, y)| {
                    let d = x * x + y * y;
                    match class {
                        0 => d <= 256,
                        1 => (110..=256).contains(&d),
                        2 => (144..=256).contains(&d) || d <= 45,
                        3 => true,
                        4 => x.abs() + y.abs() <= 16,
                        _ => x.abs() < 5 || y.abs() < 5,
                    }
                })
                .count();
            votes >= 5
        })
    })
}
fn bytes(p: &[Patch]) -> Vec<u8> {
    p.iter().flatten().flat_map(|x| x.to_le_bytes()).collect()
}
struct Gpu {
    device: g::Device,
    queue: g::Queue,
    pipeline: g::ComputePipeline,
    group: g::BindGroup,
    input: g::Buffer,
    output: g::Buffer,
    read: g::Buffer,
}
impl Gpu {
    async fn new(prototypes: &[Patch]) -> Option<Self> {
        let inst = g::Instance::new(g::InstanceDescriptor::new_without_display_handle());
        let a = inst
            .request_adapter(&g::RequestAdapterOptions {
                power_preference: g::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .ok()?;
        if matches!(a.get_info().device_type, g::DeviceType::Cpu) {
            return None;
        }
        let (device, queue) = a
            .request_device(&g::DeviceDescriptor::default())
            .await
            .ok()?;
        let shader = device.create_shader_module(g::ShaderModuleDescriptor {
            label: Some("binary shapes"),
            source: g::ShaderSource::Wgsl(
                r#"
@group(0) @binding(0) var<storage,read> weights: array<u32>;
@group(0) @binding(1) var<storage,read> samples: array<u32>;
@group(0) @binding(2) var<storage,read_write> scores: array<u32>;
@compute @workgroup_size(6)
fn main(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x; var sum=0u;
  for(var j=0u;j<8u;j++){sum+=countOneBits(weights[(i%6u)*8u+j]^samples[(i/6u)*8u+j]);}
  scores[i]=sum;
}"#
                .into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&g::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        use g::BufferUsages as U;
        let weights = device.create_buffer_init(&g::util::BufferInitDescriptor {
            label: None,
            contents: &bytes(prototypes),
            usage: U::STORAGE,
        });
        let buf = |n: usize, usage| {
            device.create_buffer(&g::BufferDescriptor {
                label: None,
                size: (n * 4) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let input = buf(MAX * N, U::STORAGE | U::COPY_DST);
        let output = buf(MAX * K, U::STORAGE | U::COPY_SRC);
        let read = buf(MAX * K, U::COPY_DST | U::MAP_READ);
        let group = device.create_bind_group(&g::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                g::BindGroupEntry {
                    binding: 0,
                    resource: weights.as_entire_binding(),
                },
                g::BindGroupEntry {
                    binding: 1,
                    resource: input.as_entire_binding(),
                },
                g::BindGroupEntry {
                    binding: 2,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        Some(Self {
            device,
            queue,
            pipeline,
            group,
            input,
            output,
            read,
        })
    }
    fn scores(&self, data: &[Patch]) -> Option<Vec<u32>> {
        let n = (data.len() * K * 4) as u64;
        self.queue.write_buffer(&self.input, 0, &bytes(data));
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            pass.dispatch_workgroups(data.len() as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.output, 0, &self.read, 0, n);
        let idx = self.queue.submit([enc.finish()]);
        let slice = self.read.slice(0..n);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(g::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(g::PollType::Wait {
                submission_index: Some(idx),
                timeout: Some(Duration::from_millis(200)),
            })
            .ok()?;
        rx.try_recv().ok()?.ok()?;
        let result = slice
            .get_mapped_range()
            .ok()?
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        self.read.unmap();
        Some(result)
    }
}
#[derive(Default)]
struct Tile {
    rgb: Vec<u8>,
    hits: Vec<usize>,
}
#[derive(Default)]
pub struct Detector {
    gpu: Option<Gpu>,
    tiles: Vec<Tile>,
    key: Option<(u64, u32, u32, Color)>,
    pub changed: usize,
    pub reused: usize,
}
impl Detector {
    pub async fn warm() -> Self {
        let gpu = Gpu::new(&bank()).await;
        Self {
            gpu,
            ..Default::default()
        }
    }
    pub fn on_gpu(&self) -> bool {
        self.gpu.is_some()
    }
    pub fn forget(&mut self) {
        self.key = None;
        self.tiles.clear()
    }
    pub fn locate(&mut self, frame: &RgbImage, surface: u64, q: Query) -> Option<(u32, u32)> {
        let (w, h) = frame.dimensions();
        if w < 8 || h < 8 || w > 4096 || h > 2160 {
            return None;
        }
        let key = (surface, w, h, q.color);
        if self.key != Some(key) {
            self.forget();
            self.key = Some(key)
        }
        let cols = w.div_ceil(32);
        self.tiles
            .resize_with((cols * h.div_ceil(32)) as usize, Tile::default);
        self.changed = 0;
        self.reused = 0;
        let mut mask = vec![0u8; (w * h) as usize];
        let raw = frame.as_raw();
        for (i, t) in self.tiles.iter_mut().enumerate() {
            let (x, y) = (i as u32 % cols * 32, i as u32 / cols * 32);
            let width = (w - x).min(32);
            let height = (h - y).min(32);
            let row = |dy: u32| {
                let start = (((y + dy) * w + x) * 3) as usize;
                &raw[start..start + width as usize * 3]
            };
            if t.rgb.len() == (width * height * 3) as usize
                && t.rgb
                    .chunks_exact(width as usize * 3)
                    .enumerate()
                    .all(|(j, r)| r == row(j as u32))
            {
                self.reused += 1;
            } else {
                self.changed += 1;
                t.hits.clear();
                t.rgb.clear();
                for dy in 0..height {
                    let line = row(dy);
                    t.rgb.extend_from_slice(line);
                    for (dx, c) in line.as_chunks::<3>().0.iter().enumerate() {
                        let (r, g, b) = (c[0] as i16, c[1] as i16, c[2] as i16);
                        if match q.color {
                            Color::Blue => b > 145 && b - r > 60 && b - g > 36,
                            Color::Red => r > 145 && r - g > 55 && r - b > 50,
                            Color::Green => g > 120 && g - r > 48 && g - b > 34,
                            Color::Yellow => r > 150 && g > 122 && r - b > 55 && g - b > 55,
                            Color::Purple => b > 135 && r > 100 && r - g > 42 && b - g > 55,
                        } {
                            t.hits.push(((y + dy) * w + x) as usize + dx)
                        }
                    }
                }
            }
            for p in &t.hits {
                mask[*p] = 1
            }
        }
        let mut queue = VecDeque::new();
        let mut patches = Vec::new();
        let mut centers = Vec::new();
        for start in self.tiles.iter().flat_map(|t| &t.hits).copied() {
            if mask[start] != 1 {
                continue;
            }
            let (mut l, mut r, mut t, mut b) = (w, 0, h, 0);
            let mut count = 0;
            queue.push_back(start as u32);
            mask[start] = 2;
            while let Some(i) = queue.pop_front() {
                count += 1;
                let (x, y) = (i % w, i / w);
                l = l.min(x);
                r = r.max(x);
                t = t.min(y);
                b = b.max(y);
                for j in [
                    i - u32::from(x > 0),
                    i + u32::from(x + 1 < w),
                    i - w * u32::from(y > 0),
                    i + w * u32::from(y + 1 < h),
                ] {
                    if mask[j as usize] == 1 {
                        queue.push_back(j);
                        mask[j as usize] = 2;
                    }
                }
            }
            let (dx, dy) = (r + 1 - l, b + 1 - t);
            if count < 30
                || dx.min(dy) < 8
                || dx.max(dy) > 384
                || dx.abs_diff(dy) * 5 > dx.max(dy)
                || l == 0
                || t == 0
                || r + 1 == w
                || b + 1 == h
            {
                continue;
            }
            if patches.len() >= MAX {
                return None;
            }
            patches.push(patch(|x, y| {
                mask[((t + (2 * y + 1) * dy / 32) * w + l + (2 * x + 1) * dx / 32) as usize] != 0
            }));
            centers.push((l + dx / 2, t + dy / 2));
        }
        if patches.is_empty() {
            return None;
        }
        let scores = self
            .gpu
            .as_ref()
            .and_then(|g| g.scores(&patches))
            .unwrap_or_else(|| {
                self.gpu = None;
                let weights = bank();
                patches
                    .iter()
                    .flat_map(|p| {
                        weights.iter().map(move |a| {
                            a.iter()
                                .zip(p)
                                .map(|(a, b)| (a ^ b).count_ones())
                                .sum::<u32>()
                        })
                    })
                    .collect()
            });
        let mut hits = centers
            .into_iter()
            .zip(scores.as_chunks::<K>().0)
            .filter(|(_, s)| {
                let best = *s.iter().min().unwrap();
                best <= 48
                    && s.iter().enumerate().any(|(i, v)| {
                        *v == best
                            && match q.shape {
                                Shape::Circle | Shape::Target => i < 3,
                                Shape::Square => i == 3,
                                Shape::Diamond => i == 4,
                            }
                    })
            });
        let p = hits.next()?.0;
        hits.all(|(x, _)| x.0.abs_diff(p.0) <= 2 && x.1.abs_diff(p.1) <= 2)
            .then_some(p)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incremental_ambiguity_and_moved_target() {
        let mut a = RgbImage::new(200, 200);
        let mut d = Detector::default();
        let q = Query::parse("point at the red circle").unwrap();
        let draw = |a: &mut RgbImage, c: i32| {
            for (x, y, p) in a.enumerate_pixels_mut() {
                if (x as i32 - c).pow(2) + (y as i32 - 90).pow(2) < 225 {
                    *p = image::Rgb([220, 10, 10])
                }
            }
        };
        draw(&mut a, 42);
        assert_eq!(d.locate(&a, 0, q), Some((42, 90)));
        draw(&mut a, 138);
        assert_eq!(d.locate(&a, 0, q), None);
        assert!(d.reused > d.changed);
        a.fill(0);
        draw(&mut a, 138);
        assert_eq!(d.locate(&a, 0, q), Some((138, 90)));
        d.locate(&a, 1, q);
        assert_eq!(d.reused, 0);
        assert!(Query::parse("don't click the red circle").is_none());
    }
}
