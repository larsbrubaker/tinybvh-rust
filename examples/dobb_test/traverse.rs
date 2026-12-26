// Instrumented traversal from tiny_bvh_dobb_test.cpp. Both layouts process
// leaf hits before descending. The example accepts equal triangle distances.
use tinybvh_rust::{math::*, DobbBvh, DobbLut, Ray, Triangle, WideNode, FAR};

pub fn compress(nodes: &mut [WideNode<8>]) {
    for i in 0..nodes.len() {
        let parent = nodes[i];
        if parent.is_leaf() {
            continue;
        }
        let children = &parent.child[..parent.child_count as usize];
        let mut lo = [FAR; 3];
        let mut hi = [-FAR; 3];
        for &j in children {
            lo = min_components(lo, nodes[j as usize].min);
            hi = max_components(hi, nodes[j as usize].max);
        }
        for k in 0..3 {
            let extent = hi[k] - lo[k];
            let mut e = if extent > 0. {
                ((extent / 255.).log2().ceil() as i32).clamp(-126, 127)
            } else {
                -126
            };
            if e < 127 && 255. * power(e) < extent {
                e += 1;
            }
            let decode = |q: f32| lo[k] + (q as u8) as f32 * power(e);
            for &j in children {
                let child = &mut nodes[j as usize];
                child.min[k] = decode(((child.min[k] - lo[k]) * power(-e)).floor());
                child.max[k] = decode(((child.max[k] - lo[k]) * power(-e)).ceil());
            }
        }
    }
}
pub(super) fn power(e: i32) -> f32 {
    if e == -127 {
        f32::from_bits(1 << 22)
    } else {
        f32::from_bits(((e + 127) as u32) << 23)
    }
}

#[derive(Clone, Copy)]
pub enum Layout<'a> {
    Wide(&'a [WideNode<8>], &'a [u32]),
    Oriented(&'a DobbBvh<'a>),
}
#[derive(Clone, Copy, Default)]
struct Child {
    distance: f32,
    first: u32,
    count: u32,
}
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Stats {
    pub rays: u64,
    pub nodes: u64,
    pub boxes: u64,
    pub triangles: u64,
}

fn triangle(ray: &mut Ray, [a, b, c]: Triangle, id: u32) -> bool {
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let h = cross(ray.direction, e2);
    let det = dot(e1, h);
    if det == 0. {
        return false;
    }
    let inv = 1. / det;
    let s = sub(ray.origin, a);
    let u = inv * dot(s, h);
    let q = cross(s, e1);
    let v = inv * dot(ray.direction, q);
    if !(u >= 0. && v >= 0. && u + v <= 1.) {
        return false;
    }
    let t = inv * dot(e2, q);
    if !(t >= 0. && t <= ray.hit.t) {
        return false;
    }
    ray.hit.t = t;
    ray.hit.u = u;
    ray.hit.v = v;
    ray.set_hit_prim(id);
    true
}

impl Layout<'_> {
    pub fn query<const SHADOW: bool>(
        self,
        mesh: &[Triangle],
        ray: &mut Ray,
        stats: &mut Stats,
        stack: &mut Vec<(u32, f32)>,
    ) -> u32 {
        stats.rays += 1;
        stack.clear();
        stack.push((0, -FAR));
        let mut leaves = 0;
        while let Some((idx, entry)) = stack.pop() {
            if !SHADOW && entry >= ray.hit.t {
                continue;
            }
            stats.nodes += 1;
            let mut children = [Child::default(); 8];
            let mut used = 0;
            let mut accept = |child: Child| {
                stats.boxes += 1;
                if child.distance < FAR {
                    let mut pos = used;
                    while !SHADOW && pos > 0 && children[pos - 1].distance > child.distance {
                        children[pos] = children[pos - 1];
                        pos -= 1;
                    }
                    children[pos] = child;
                    used += 1;
                }
            };
            let order = match self {
                Self::Wide(nodes, ids) => {
                    let n = &nodes[idx as usize];
                    for &j in &n.child[..n.child_count as usize] {
                        let child = &nodes[j as usize];
                        accept(Child {
                            distance: ray.intersect_aabb(child.min, child.max),
                            first: if child.is_leaf() { child.first_tri } else { j },
                            count: child.tri_count,
                        });
                    }
                    ids
                }
                Self::Oriented(tree) => {
                    let n = &tree.nodes()[idx as usize];
                    let mut local = *ray;
                    if n.rotation() != 255 {
                        let m = DobbLut::get().rotations[n.rotation() as usize];
                        let project =
                            |v| std::array::from_fn(|i| dot([m[0][i], m[1][i], m[2][i]], v));
                        local.origin = project(ray.origin);
                        local.direction = project(ray.direction);
                    }
                    let step = n.exponent.map(|e| power(e as i32));
                    for (s, &meta) in n.meta.iter().enumerate() {
                        if meta == 0 {
                            continue;
                        }
                        let decode = |v: &[[u8; 8]; 3]| {
                            std::array::from_fn(|k| n.min[k] + v[k][s] as f32 * step[k])
                        };
                        let distance = local.intersect_aabb(decode(&n.lo), decode(&n.hi));
                        let (first, count) = if n.interior_mask & (1 << s) != 0 {
                            (
                                n.child_base() + (n.interior_mask & ((1 << s) - 1)).count_ones(),
                                0,
                            )
                        } else {
                            (
                                n.triangle_base + u32::from(meta & 31),
                                (meta >> 5).count_ones(),
                            )
                        };
                        accept(Child {
                            distance,
                            first,
                            count,
                        });
                    }
                    tree.primitive_indices()
                }
            };
            // MBVH shadow leaves pop from a LIFO stack. DOBB consumes its
            // shadow mask from the low bit. Interior pushes agree on both.
            for i in 0..used {
                let c = children[if SHADOW && matches!(self, Self::Wide(..)) {
                    used - 1 - i
                } else {
                    i
                }];
                if c.count == 0 {
                    continue;
                }
                if !SHADOW && c.distance >= ray.hit.t {
                    break;
                }
                leaves += 1;
                for &id in &order[c.first as usize..(c.first + c.count) as usize] {
                    stats.triangles += 1;
                    if triangle(ray, mesh[id as usize], id) && SHADOW {
                        return 1;
                    }
                }
            }
            for i in 0..used {
                let c = children[if SHADOW { i } else { used - 1 - i }];
                if c.count == 0 && (SHADOW || c.distance < ray.hit.t) {
                    stack.push((c.first, c.distance))
                }
            }
        }
        if SHADOW {
            0
        } else {
            leaves
        }
    }
}
