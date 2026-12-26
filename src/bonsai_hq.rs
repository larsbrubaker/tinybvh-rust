// Bonsai HQ (Ganestam & Doggett). Compare keeping a straddling primitive
// intact with clipping it at the current plane. Child budgets include room
// for new fragments. Each child owns its inputs and retains emission order.
use super::{geometry::Geometry, tree::longest_axis, Fragment, Node};

#[path = "bonsai_hq_context.rs"]
pub(crate) mod context;

#[derive(Clone, Copy)]
struct Plane {
    axis: usize,
    twice: f32,
}
impl Plane {
    fn midpoint(bounds: Node) -> Option<Self> {
        let axis = longest_axis(bounds);
        let twice = (bounds.min[axis] + bounds.max[axis]) * 0.5;
        (twice > bounds.min[axis]).then_some(Self { axis, twice })
    }
    fn side(self, f: Fragment) -> usize {
        usize::from(f.min[self.axis] + f.max[self.axis] >= self.twice)
    }
    fn crosses(self, f: Fragment) -> bool {
        let p = self.twice * 0.5;
        f.min[self.axis] < p && f.max[self.axis] > p
    }
    // Upstream classifies children while distributing their parent.
    // Use the same predicted plane unless it puts every center on one side.
    fn predicted(self, mut bounds: Node, side: usize) -> Option<Self> {
        if side == 0 {
            bounds.max[self.axis] = self.twice
        } else {
            bounds.min[self.axis] = self.twice
        }
        Self::midpoint(bounds)
    }
}

fn accumulate(n: &mut Node, f: Fragment) {
    n.grow(f.min, f.max);
    n.tri_count += 1;
}

fn cost(n: Node) -> f32 {
    if n.is_leaf() {
        n.surface_area() * n.tri_count as f32
    } else {
        0.
    }
}

struct Partition<'a> {
    prep: crate::hq_slicing::Preparation,
    geometry: Geometry<'a>,
    threshold: usize,
}
impl Partition<'_> {
    fn cut(&self, f: Fragment, plane: Plane) -> [Option<Fragment>; 2] {
        f.cut(self.geometry.triangle(f.id), plane.axis, plane.twice * 0.5)
    }

    fn classify(&self, source: &[Fragment], plane: Plane) -> [[Node; 2]; 2] {
        self.classify_with(source, plane, |_, _| {})
    }
    fn classify_with(
        &self,
        source: &[Fragment],
        plane: Plane,
        mut record: impl FnMut(usize, u8),
    ) -> [[Node; 2]; 2] {
        let mut whole = [Node::empty(); 2];
        let mut clipped = whole;
        for (i, &f) in source.iter().enumerate() {
            let side = plane.side(f);
            accumulate(&mut whole[side], f);
            let mut mask = side as u8;
            if plane.crosses(f) {
                let halves = self.cut(f, plane);
                mask |= 2 | ((halves[0].is_some() as u8) << 2) | ((halves[1].is_some() as u8) << 3);
                if mask >> 2 != 0 {
                    record(i, mask);
                    for (n, h) in clipped.iter_mut().zip(halves) {
                        if let Some(piece) = h {
                            accumulate(n, piece)
                        }
                    }
                    continue;
                }
            }
            record(i, mask);
            accumulate(&mut clipped[side], f);
        }

        [whole, clipped]
    }

    fn choose([whole, clipped]: [[Node; 2]; 2], capacity: usize) -> (bool, usize, usize) {
        let split = clipped.iter().all(Node::is_leaf)
            && clipped[0].tri_count as usize + clipped[1].tri_count as usize <= capacity
            && cost(clipped[0]) + cost(clipped[1]) < cost(whole[0]) + cost(whole[1]);
        let [l, r] = if split { clipped } else { whole };
        let (nl, nr) = (l.tri_count as usize, r.tri_count as usize);

        (split, nl, nr)
    }

    fn distribute(
        &self,
        source: &[Fragment],
        plane: Plane,
        split: bool,
        nl: usize,
        nr: usize,
    ) -> [Vec<Fragment>; 2] {
        self.emit(source, plane, split, nl, nr, |i| {
            let f = source[i];
            plane.side(f) as u8 | if split && plane.crosses(f) { 2 } else { 0 }
        })
    }
    fn emit(
        &self,
        source: &[Fragment],
        plane: Plane,
        split: bool,
        nl: usize,
        nr: usize,
        mask: impl Fn(usize) -> u8,
    ) -> [Vec<Fragment>; 2] {
        let mut children = [Vec::with_capacity(nl), Vec::with_capacity(nr)];
        for (i, &f) in source.iter().enumerate() {
            let m = mask(i);
            if split && m & 2 != 0 {
                let halves = self.cut(f, plane);
                if halves.iter().any(Option::is_some) {
                    for (child, h) in children.iter_mut().zip(halves) {
                        if let Some(piece) = h {
                            child.push(piece)
                        }
                    }
                    continue;
                }
            }
            children[(m & 1) as usize].push(f);
        }

        children
    }

    fn divide(
        &self,
        source: Vec<Fragment>,
        capacity: usize,
        depth: u32,
        predicted: Option<Plane>,
        workers: usize,
    ) -> Vec<Vec<Fragment>> {
        if source.len() <= self.threshold || depth == 64 {
            return vec![source];
        }
        let mut bounds = Node::empty();
        for f in &source {
            let c = std::array::from_fn(|i| f.min[i] + f.max[i]);
            bounds.grow(c, c);
        }
        let Some(plane) = predicted
            .filter(|p| bounds.min[p.axis] < p.twice && bounds.max[p.axis] >= p.twice)
            .or_else(|| Plane::midpoint(bounds))
        else {
            return vec![source];
        };
        let children = context::divide(self, &source, plane, capacity, workers, None);
        let [nl, nr] = children.each_ref().map(Vec::len);
        drop(source);
        let [a, b] = children;
        let (lc, rc) = crate::partition::hq_capacity(capacity, nl, nr);
        let left = |w| self.divide(a, lc, depth + 1, plane.predicted(bounds, 0), w);
        let right = |w| self.divide(b, rc, depth + 1, plane.predicted(bounds, 1), w);
        let (mut first, second) = if workers > 1 && nl.max(nr) > 5000 {
            let (lw, rw) = crate::partition::worker_split(workers);
            std::thread::scope(|scope| {
                let handle = scope.spawn(move || right(rw));
                (left(lw), handle.join().unwrap())
            })
        } else {
            (left(1), right(1))
        };
        first.extend(second);
        first
    }
}

pub(super) fn partition(
    geometry: Geometry<'_>,
    frags: Vec<Fragment>,
    workers: usize,
    capacity: usize,
    prep: crate::hq_slicing::Preparation,
) -> (Vec<Fragment>, Vec<Node>) {
    let n = frags.len();
    let threshold = threshold(n);
    let groups = Partition {
        prep,
        geometry,
        threshold,
    }
    // BuildBonsaiHQ takes half the allocated binary pool. A previous
    // larger build can leave more room for clipping than a fresh tree.
    .divide(frags, capacity, 0, None, workers);
    let total = groups.iter().map(Vec::len).sum();
    let mut ordered = Vec::with_capacity(total);
    let mut cells = Vec::with_capacity(groups.len());
    for group in groups {
        let (left_first, tri_count, _) =
            crate::partition::cell_span(ordered.len(), group.len(), total);
        cells.push(Node {
            left_first,
            tri_count,
            ..Node::empty()
        });
        ordered.extend(group);
    }
    (ordered, cells)
}

fn threshold(n: usize) -> usize {
    let scale = ((n as f32 - 100000.) / 3900000.).clamp(0., 1.);
    1024.max(512 + (7680. * scale) as usize)
}
