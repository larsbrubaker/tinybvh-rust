use super::{assets::*, gpu::*, scene::*};
fn wait(g: &Gpu, r: Readback) -> Vec<u32> {
    let start = std::time::Instant::now();
    loop {
        if let Some(data) = r.poll(g) {
            return data.unwrap();
        }
        assert!(start.elapsed().as_secs() < 120);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}
#[test]
#[ignore = "requires the reference assets and a compute device"]
fn all_views() {
    let h = agg_gui_wgpu::HeadlessGpu::shared().unwrap();
    let g = Gpu {
        device: h.device().clone(),
        queue: h.queue().clone(),
    };
    for &(id, _) in MODELS {
        eprintln!("Rendering {id}");
        let mut s = Scene::load(id, request(id).recv().unwrap().unwrap(), 1).unwrap();
        match &mut s {
            Scene::Mesh(v) => {
                let pixels = v.render(300, 1., 2, 0);
                assert_eq!(pixels.len(), 300 * 200 * 4);
                if matches!(
                    id,
                    "minimal_gpu" | "cw_edges" | "cw_transform" | "minimal_amd"
                ) {
                    let (job, reference) = Compute::batch(&g, v, id);
                    let data = wait(&g, job);
                    assert_eq!(data.len(), reference.len());
                    for (i, (actual, expected)) in data
                        .chunks_exact(16)
                        .zip(reference.chunks_exact(16))
                        .enumerate()
                    {
                        if i < 1024 {
                            assert_eq!(actual[12..], expected[12..], "{id} primary {i}");
                        } else {
                            assert_eq!(actual[12], expected[12], "{id} shadow {i}");
                        }
                    }
                }
            }
            Scene::Dragon(v, m, n) => {
                let mut j = Compute::dragons(&g, v, m, n);
                let d = wait(&g, j.check(v));
                assert_eq!(d.len(), 17775 * 32);
                for (i, r) in v.reference().chunks_exact(5).enumerate() {
                    let offset = i * 16 + 12;
                    assert_eq!(d[offset..offset + 4], r[..4]);
                    assert_eq!((d[d.len() / 2 + offset] == 1f32.to_bits()) as u32, r[4]);
                }
                let pixels = wait(&g, j.sample(v, 1));
                assert_eq!(pixels.len(), 1280 * 720 * 4);
            }
            Scene::Hair(v) => {
                let mut j = Compute::hair(&g, v);
                let p = wait(&g, j.trace(v));
                assert_eq!(p.len(), 1280 * 720);
                assert!(p.iter().any(|w| *w != p[0]));
            }
            Scene::Ascii(t, _) => assert!(t.len() > 6000),
            _ => {
                let (w, p) = s.cpu(id, 1).unwrap();
                assert_eq!(p.len() % (w as usize * 4), 0);
                assert!(p.len() > 10000);
            }
        }
    }
}

#[test]
#[ignore = "requires GPU, presets and reference submodule"]
fn reference_frames() {
    let h = agg_gui_wgpu::HeadlessGpu::shared().unwrap();
    let mut app = super::Explorer::new(Gpu {
        device: h.device().clone(),
        queue: h.queue().clone(),
    });
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/frames");
    std::fs::create_dir_all(&dir).unwrap();
    let cubes = dir.with_file_name("cubes");
    std::fs::create_dir_all(&cubes).unwrap();
    for (i, &(id, _)) in MODELS.iter().enumerate() {
        app.choose(i);
        let start = std::time::Instant::now();
        while app.loading.is_some() || app.readback.is_some() || app.dirty {
            app.poll().unwrap();
            assert!(start.elapsed().as_secs() < 180);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let data = match &app.scene {
            Scene::Ascii(text, _) => text.as_bytes(),
            _ => app.frame.as_slice(),
        };
        assert!(!data.is_empty());
        eprintln!("{id} {} {}", data.len(), app.status);
        std::fs::write(dir.join(id), data).unwrap();
        if !matches!(app.scene, Scene::Ascii(..)) {
            std::fs::write(cubes.join(id), app.hud.paint()).unwrap();
        }
        if id == "pt" {
            let sequence = dir.with_file_name("pt");
            std::fs::create_dir_all(&sequence).unwrap();
            let initial = app.frame.clone();
            for (name, samples) in [("step", 2), ("ortho", 1), ("refine", 2), ("reset", 1)] {
                match name {
                    "ortho" => {
                        assert!(app.hud.shortcut('o'));
                        app.change();
                    }
                    "reset" => app.reset(),
                    _ => {
                        app.tick += 1;
                        app.dirty = true;
                    }
                }
                app.poll().unwrap();
                let Scene::Path(scene) = &app.scene else {
                    unreachable!()
                };
                assert_eq!(scene.samples(), samples);
                assert_eq!(app.frame == initial, name == "reset");
                std::fs::write(sequence.join(name), app.frame.as_slice()).unwrap();
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU"]
fn retina_scene_dropdown() {
    use agg_gui::{Color, ComboBox, MouseButton, Size};
    let h = agg_gui_wgpu::HeadlessGpu::shared().unwrap();
    let old = agg_gui::device_scale();
    agg_gui::device_scale::set_device_scale(2.);
    let mut app = super::app(h.device().clone(), h.queue().clone(), None);
    let mut frame = agg_gui_wgpu::HeadlessFrame::new(h, 2400, 1480);
    let render = |app: &mut agg_gui::App, frame: &mut agg_gui_wgpu::HeadlessFrame| {
        app.layout(Size::new(2400., 1480.));
        frame.render_app(Color::rgb(0., 0., 0.), app);
    };
    render(&mut app, &mut frame);
    let widgets = app.root().children();
    assert_eq!(
        widgets
            .iter()
            .filter(|w| w.type_name() == "ComboBox")
            .count(),
        3
    );
    for name in ["Button", "SegmentedControl", "Checkbox", "Label"] {
        assert!(widgets.iter().any(|w| w.type_name() == name), "{name}");
    }
    let click = |app: &mut agg_gui::App, p: agg_gui::Point| {
        let (x, y) = (p.x * 2., (740. - p.y) * 2.);
        app.on_mouse_move(x, y);
        app.on_mouse_down(x, y, MouseButton::Left, Default::default());
        app.on_mouse_up(x, y, MouseButton::Left, Default::default());
    };
    let center = widgets[0].bounds().center();
    click(&mut app, center);
    render(&mut app, &mut frame);
    let combo = app.root().children()[0]
        .as_any()
        .unwrap()
        .downcast_ref::<ComboBox>()
        .unwrap();
    let row = combo.open_list_item_rect(2).unwrap();
    let pixels = frame.read_rgba().unwrap();
    let i = 4 * (((740. - row.center().y) * 2.) as usize * 2400 + ((row.x + 4.) * 2.) as usize);
    let bg = agg_gui::theme::current_visuals().widget_bg.to_rgba8();
    assert_eq!(&pixels[i..i + 4], &[bg.r, bg.g, bg.b, 255]);
    click(&mut app, row.center());
    render(&mut app, &mut frame);
    let combo = app.root().children()[0]
        .as_any()
        .unwrap()
        .downcast_ref::<ComboBox>()
        .unwrap();
    assert_eq!(combo.selected(), 2);
    assert!(combo.open_list_rect().is_none());
    agg_gui::device_scale::set_device_scale(old);
}

#[test]
#[ignore = "requires a GPU"]
fn orbit_then_hover() {
    use agg_gui::{Color, MouseButton, Size};
    let h = agg_gui_wgpu::HeadlessGpu::shared().unwrap();
    let mut explorer = super::Explorer::new(Gpu {
        device: h.device().clone(),
        queue: h.queue().clone(),
    });
    explorer.builder = 2;
    explorer.scene = Scene::Mesh(tinybvh_demo::Viewer::sphere_flake(2));
    explorer.mode = 2;
    explorer.reset();
    let mut app = agg_gui::App::new(Box::new(explorer));
    let mut frame = agg_gui_wgpu::HeadlessFrame::new(h, 1200, 740);
    app.layout(Size::new(1200., 740.));
    let mut capture = |app: &mut agg_gui::App| {
        frame.render_app(Color::rgb(0., 0., 0.), app);
        let pixels = frame.read_rgba().unwrap();
        (150..209)
            .flat_map(|y| {
                pixels[4 * (1200 * y + 776)..4 * (1200 * y + 840)]
                    .iter()
                    .copied()
            })
            .collect::<Vec<_>>()
    };
    let initial = capture(&mut app);
    app.on_mouse_down(320., 360., MouseButton::Left, Default::default());
    for i in 1..=6 {
        app.on_mouse_move(320. + i as f64 * 36., 360.);
        capture(&mut app);
    }
    app.on_mouse_up(536., 360., MouseButton::Left, Default::default());
    let after = capture(&mut app);
    assert!(initial != after);
    for i in 0..30 {
        app.on_mouse_move(100. + i as f64 * 10., 420.);
        assert!(capture(&mut app) == after, "cube changed on hover {i}");
    }
}

#[test]
#[ignore = "requires GPU and reference assets"]
fn example_controls() {
    use agg_gui::{Color, MouseButton, Size};
    let h = agg_gui_wgpu::HeadlessGpu::shared().unwrap();
    let mut frame = agg_gui_wgpu::HeadlessFrame::new(h, 1200, 740);
    for id in ["optimizer", "voxel", "pt", "wavefront"] {
        let mut explorer = super::Explorer::new(Gpu {
            device: h.device().clone(),
            queue: h.queue().clone(),
        });
        let i = MODELS.iter().position(|m| m.0 == id).unwrap();
        explorer
            .load(i, request(id).recv().unwrap().unwrap())
            .unwrap();
        let mut app = agg_gui::App::new(Box::new(explorer));
        app.layout(Size::new(1200., 740.));
        let mut render = |app: &mut agg_gui::App| {
            frame.render_app(Color::rgb(0., 0., 0.), app);
            app.root()
                .children()
                .iter()
                .filter_map(|w| {
                    w.as_any()?
                        .downcast_ref::<agg_gui::Label>()
                        .map(|l| l.text_str())
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        let click = |app: &mut agg_gui::App, y| {
            app.on_mouse_move(1020., y);
            app.on_mouse_down(1020., y, MouseButton::Left, Default::default());
            app.on_mouse_up(1020., y, MouseButton::Left, Default::default());
        };
        let labels = render(&mut app);
        eprintln!("{id} {labels}");
        match id {
            "optimizer" => {
                let bins = |app: &agg_gui::App| {
                    app.root()
                        .children()
                        .iter()
                        .find_map(|w| {
                            w.as_any()?
                                .downcast_ref::<agg_gui::Slider>()
                                .map(|s| s.value())
                        })
                        .unwrap()
                };
                assert_eq!(bins(&app), 33.5);
                assert!(labels.contains("15.273"));
                click(&mut app, 257.);
                assert!(render(&mut app).contains("6 / 240"));
                click(&mut app, 171.);
                assert!(render(&mut app).contains("15.273"));
                click(&mut app, 257.);
                for _ in 0..39 {
                    assert!(render(&mut app).contains("/ 240"));
                }
                let best = render(&mut app);
                assert_eq!(bins(&app), 10.);
                assert!(
                    best.contains("14.965") && best.contains("15991 nodes"),
                    "{best}"
                );
            }
            "voxel" => assert!(labels.contains("44692 voxels") && labels.contains("375 bricks")),
            _ => {
                assert!(labels.contains("1 spp") && labels.contains("triangles"));
                click(&mut app, 171.);
                assert!(render(&mut app).contains("2 spp"));
            }
        }
    }
}

#[test]
fn courtyard_reset_matches_primary_ray_basis() {
    use tinybvh_demo::hud::{example_pose, lens, Hud};
    let mut hud = Hud::new();
    for id in ["pt", "wavefront"] {
        hud.orbit(1.2, -0.4);
        hud.reset(kind(id));
        let mut pose = hud.pose();
        pose.truncate(5);
        pose.extend([0., 0., 1.]);
        example_pose(&pose);
        let view = lens([0., 30., 0.].into(), [-1., 0., 0.].into()).unwrap();
        example_pose(&[]);
        assert!(!view.ortho);
        assert!(view.dir.distance([-1., 0., 0.].into()) < 1e-6);
        assert!(view.right.distance([0., 0., 1.].into()) < 1e-6);
        assert!(view.up.distance([0., 0.8, 0.].into()) < 1e-6);
    }
}

#[test]
#[ignore = "renders Sponza frames for the browser control test"]
fn oriented_views() {
    let mut scene = Scene::load("xray", request("xray").recv().unwrap().unwrap(), 1).unwrap();
    let Scene::Xray(view) = &mut scene else {
        unreachable!()
    };
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/dobb");
    std::fs::create_dir_all(&dir).unwrap();
    for (wide, heat, camera, samples) in [
        (false, false, 0, 1),
        (true, false, 0, 1),
        (true, true, 0, 2),
        (false, true, 0, 1),
        (false, true, 1, 1),
        (true, true, 23, 8),
    ] {
        view.wide = wide;
        view.heat = heat;
        view.camera = camera;
        let preview = view.preview();
        assert_eq!(preview.len(), 100 * 100 * 4);
        assert!(preview.chunks_exact(4).all(|p| p[3] == 255));
        for sample in 1..=samples {
            let pixels = view.frame(sample);
            if !heat {
                // The X-ray uses only primary hits. Every fourth full-size
                // pixel traces exactly the same ray as the preview.
                for (i, pixel) in preview.chunks_exact(4).enumerate() {
                    let start = ((i / 100) * 400 + i % 100) * 16;
                    assert_eq!(pixel, &pixels[start..start + 4], "preview {i}");
                }
            }
            assert_eq!(pixels.len(), 400 * 400 * 4);
            assert!(view.work.iter().all(|&v| v > 0));
            let name = format!("{}-{}-{camera}-{sample}", wide as u8, heat as u8);
            std::fs::write(dir.join(name), pixels).unwrap();
        }
    }
}
