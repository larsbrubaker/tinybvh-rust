use super::*;
impl Explorer {
    pub(super) fn paint_comparison(&mut self, c: &mut dyn DrawCtx) {
        let palette = agg_gui::theme::current_visuals();
        let rows = self.comparison.as_mut().unwrap();
        if let Scene::Mesh(v) = &self.scene {
            if rows.len() < BUILDERS.len() {
                rows.push(v.measure(rows.len() as u8, self.zoom));
            }
        }
        let x = (self.bounds.width - 730.) / 2.;
        let y = self.bounds.height / 2. + 253.;
        fill(
            c,
            Rect::new(x - 14., y - 506., 758., 555.),
            palette.window_fill,
        );
        label(c, "Compare BVHs", x, y + 13., 21., palette.text_link);
        label(c,"Current mesh  ·  98,304 camera rays  ·  single-thread traversal  ·  median of 3 warm passes",x,y-15.,14.,palette.text_dim);
        for (i, heading) in [
            "Rust builder",
            "Build ms",
            "Nearest MRays/s",
            "Any MRays/s",
            "Hits",
        ]
        .iter()
        .enumerate()
        {
            label(
                c,
                heading,
                x + [0., 175., 297., 466., 630.][i],
                y - 51.,
                14.,
                palette.text_link,
            );
        }
        for (i, row) in rows.iter().enumerate() {
            let top = y - 78. - i as f64 * 25.;
            let color = if row.hits[0] != rows[0].hits[0] || row.hits[0] != row.hits[1] {
                palette.warning_color()
            } else {
                palette.text_color
            };
            label(c, BUILDERS[i], x, top, 14., palette.text_color);
            for (k, val) in [row.build_ms, row.nearest, row.any].iter().enumerate() {
                let best = rows.iter().map(|r| [r.build_ms, r.nearest, r.any][k]).fold(
                    if k == 0 { f64::MAX } else { 0. },
                    if k == 0 { f64::min } else { f64::max },
                );
                label(
                    c,
                    &format!("{val:.2}"),
                    x + [175., 297., 466.][k],
                    top,
                    14.,
                    if *val == best {
                        palette.text_link
                    } else {
                        palette.text_color
                    },
                );
            }
            label(c, &format!("{}", row.hits[0]), x + 630., top, 14., color);
        }
        label(c,"Upstream C++  ·  Crytek Sponza  ·  approximate values from TinyBVH’s preliminary chart",x,y-350.,14.,palette.text_link);
        for (i, r) in [
            ["Library", "Fast build ms", "Nearest MRays/s", "Any MRays/s"],
            ["TinyBVH", "6.7", "16", "36"],
            ["Embree", "17.5", "6", "23"],
            ["Madmann91", "13", "2", "—"],
        ]
        .iter()
        .enumerate()
        {
            for (j, t) in r.iter().enumerate() {
                label(
                    c,
                    t,
                    x + 175. * j as f64,
                    y - 379. - i as f64 * 25.,
                    14.,
                    palette.text_color,
                );
            }
        }
        label(
            c,
            "Different machine and workload. Compare rows within each table only.",
            x,
            y - 486.,
            13.,
            palette.text_dim,
        );
    }
}
