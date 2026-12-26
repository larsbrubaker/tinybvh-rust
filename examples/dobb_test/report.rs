// Formatted tables from printMBVHSAH, printDOBBSAHAndStats and printStats.
use super::traverse::{power, Stats};
use std::fmt::Write;
use tinybvh_rust::{math::sub, DobbBvh, Vec3, WideNode};

fn area(lo: Vec3, hi: Vec3) -> f32 {
    let [x, y, z] = sub(hi, lo);
    2. * (x * y + y * z + z * x)
}

#[derive(Clone, Copy, Default)]
struct Row {
    sa: [f32; 2],
    count: [u32; 2],
    rotated: [u32; 2],
}
impl Row {
    fn add(&mut self, leaf: bool, rotated: bool, area: f32) {
        let i = usize::from(leaf);
        self.sa[i] += area;
        self.count[i] += 1;
        self.rotated[i] += u32::from(rotated);
    }
    fn print(self, out: &mut String, label: &str, root: f32, oriented: bool) {
        let (first, w) = if oriented { (12, 12) } else { (16, 8) };
        write!(out, "{label:<first$}").unwrap();
        let [a, b] = self.sa;
        for v in [a, b, a + b] {
            write!(out, " | {:>w$.3}", v / root).unwrap();
        }
        if oriented {
            let [i, l] = self.count;
            let [r, s] = self.rotated;
            for (part, all) in [(r, i), (s, l), (r + s, i + l)] {
                let pct = 100. * part as f32 / all.max(1) as f32;
                write!(out, " | {pct:>12.3}").unwrap();
            }
        }
        out.push_str(" | \n");
    }
}
pub fn hierarchy(nodes: &[WideNode<8>], tree: &DobbBvh<'_>) -> String {
    let root = area(nodes[0].min, nodes[0].max);
    let mut out = String::new();
    let mut rows = vec![Row::default()];
    let mut total = Row::default();
    let mut stack = vec![(0u32, 0usize)];
    while let Some((i, d)) = stack.pop() {
        let n = &nodes[i as usize];
        if rows.len() <= d {
            rows.resize(d + 1, Row::default())
        }
        let a = area(n.min, n.max);
        rows[d].add(n.is_leaf(), false, a);
        // The reference sums wide areas in visitation order.
        total.add(n.is_leaf(), false, a);
        for &child in &n.child[..n.child_count as usize] {
            stack.push((child, d + 1));
        }
    }
    writeln!(
        out,
        "{:<16} | {:>8} | {:>8} | {:>8} | ",
        "MBVH8 Nodes", "Internal", "Leaf", "All"
    )
    .unwrap();
    total.print(&mut out, "Total SAH:", root, false);
    for (i, row) in rows.iter().enumerate() {
        row.print(&mut out, &format!("SAH at depth {i}:"), root, false);
    }
    out.push('\n');
    rows.clear();
    rows.push(Row::default());
    rows[0].add(false, false, root);
    stack.push((0, 0));
    while let Some((i, d)) = stack.pop() {
        let n = &tree.nodes()[i as usize];
        let level = (d + 1).min(127);
        if rows.len() <= level {
            rows.resize(level + 1, Row::default())
        }
        let step = n.exponent.map(|e| power(e as i32));
        for (s, &meta) in n.meta.iter().enumerate() {
            if meta == 0 {
                continue;
            }
            let decode =
                |v: &[[u8; 8]; 3]| std::array::from_fn(|k| n.min[k] + v[k][s] as f32 * step[k]);
            let leaf = n.interior_mask & (1 << s) == 0;
            rows[level].add(
                leaf,
                n.rotation() != 255,
                area(decode(&n.lo), decode(&n.hi)),
            );
            if !leaf {
                let next = n.child_base() + (n.interior_mask & ((1 << s) - 1)).count_ones();
                stack.push((next, d + 1));
            }
        }
    }
    // The DOBB table instead reduces each depth after traversal.
    total = Row::default();
    for row in &rows {
        for i in 0..2 {
            total.sa[i] += row.sa[i];
            total.count[i] += row.count[i];
            total.rotated[i] += row.rotated[i];
        }
    }
    write!(out, "{:<12}", "DOBB Nodes").unwrap();
    for label in [
        "Internal SAH",
        "Leaf SAH",
        "All SAH",
        "Int. rot. %",
        "Leaf rot. %",
        "All rot. %",
    ] {
        write!(out, " | {label:>12}").unwrap();
    }
    out.push_str(" | \n");
    total.print(&mut out, "Total:", root, true);
    for (i, row) in rows.iter().enumerate() {
        row.print(&mut out, &format!("Depth {i}:"), root, true);
    }
    out.push('\n');
    out
}

pub fn traversal(out: &mut String, name: &str, stats: [Stats; 3]) {
    let mut all = Stats::default();
    for s in stats {
        all.rays += s.rays;
        all.nodes += s.nodes;
        all.boxes += s.boxes;
        all.triangles += s.triangles;
    }
    let columns = [stats[0], stats[1], stats[2], all];
    writeln!(
        out,
        "{name:<35} | {:>15} | {:>15} | {:>15} | {:>15} | ",
        "Primary Rays", "Secondary Rays", "Shadow Rays", "All Rays"
    )
    .unwrap();
    write!(out, "{:<35}", "Number of rays:").unwrap();
    for s in columns {
        write!(out, " | {:>15}", s.rays).unwrap();
    }
    out.push_str(" | \n");
    for (label, values) in [
        ("Avg nodes visited per ray:", columns.map(|s| s.nodes)),
        ("Avg boxes intersected per ray:", columns.map(|s| s.boxes)),
        (
            "Avg triangles intersected per ray:",
            columns.map(|s| s.triangles),
        ),
    ] {
        write!(out, "{label:<35}").unwrap();
        for (s, n) in columns.into_iter().zip(values) {
            write!(out, " | {:>15.3}", n as f64 / s.rays.max(1) as f64).unwrap();
        }
        out.push_str(" | \n");
    }
    out.push('\n');
}
