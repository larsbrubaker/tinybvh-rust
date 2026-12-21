use std::{fs, process::Command};
fn source(name: &str, namespace: &str) -> String {
    let text = fs::read_to_string(format!("cpp-reference/examples/tiny_bvh_{name}.cpp")).unwrap();
    let section = |start: &str, end: &str| {
        let s = &text[text.find(start).unwrap()..];
        &s[..s.find(end).unwrap()]
    };
    // The only omitted Tick operations copy device pixels and set a title.
    format!(
        r#"
namespace {namespace} {{
{}
{}
{}
pick(r,I);
}}
void grid(fenster& f) {{
{}
pick(r,I);
}}
void run() {{
    bvh.settings.enableThreading = false;
    Init();
    fenster f;
    for (const char* keys : {{"", "", "AWR\024\021", "DSF\023\022", "", "ADWSRF", ""}}) {{
        memset(f.keys,0,sizeof(f.keys));
        while (*keys) f.keys[int(*keys++)] = 1;
        f.x = 640; f.y = 360;
        Tick(1.f/32, f, nullptr);
        for (f.y=0; f.y<720; f.y+=16)
            for (f.x=0; f.x<1280; f.x+=16) grid(f);
    }}
    free64(tris);
}}
}}
"#,
        section("#define SCRWIDTH", "#include"),
        section("// Application variables", "pixels->CopyFromDevice"),
        section("float mousex", "// print frame"),
        section("float mousex", "// print frame")
    )
}

fn compile() -> std::path::PathBuf {
    let base = format!("target/amd-example-{}", std::process::id());
    let inc = format!("{base}.inc");
    fs::write(
        &inc,
        source("amd_hwrt", "box32") + &source("amd_hwrt_bvh8", "gfx12"),
    )
    .unwrap();
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-fno-strict-aliasing",
                "-pthread",
                "-Icpp-reference",
                "tests/amd_example.cpp",
                "-o",
                &base
            ])
            .arg(format!(
                "-DAMD_HOST=\"{}\"",
                fs::canonicalize(&inc).unwrap().display()
            ))
            .status()
            .unwrap()
            .success()
    );
    fs::remove_file(inc).unwrap();
    fs::canonicalize(base).unwrap()
}

#[test]
fn host_uploads() {
    let exe = compile();
    for layout in [4, 8] {
        let output = Command::new(&exe)
            .arg(layout.to_string())
            .current_dir("cpp-reference")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        compare(layout, &output.stdout);
    }
    fs::remove_file(exe).unwrap();
}

#[path = "../examples/amd/host.rs"]
mod host;
fn compare(layout: u32, mut input: &[u8]) {
    let scene = host::Scene::load().unwrap();
    // Keep the reference serial. Exercise native worker selection in release.
    let threads = if cfg!(debug_assertions) { 1 } else { 0 };
    let (tree, nodes) = scene.build(layout, threads);
    let mut check = |label: &str, data: &[u8]| {
        let (expected, rest) = input.split_at(data.len());
        if data != expected {
            let i = data.iter().zip(expected).position(|(a, b)| a != b).unwrap();
            panic!(
                "AMD{layout} {label} byte {i}, Rust {}, C++ {}",
                data[i], expected[i]
            );
        }
        input = rest;
    };
    for size in host::SCRATCH {
        check("scratch", &size.to_ne_bytes());
    }
    for (label, data) in [
        ("noise", &scene.noise),
        ("nodes", &nodes),
        ("triangles", &scene.tris),
    ] {
        check(label, &(data.len() as u32).to_ne_bytes());
        check(label, data);
    }
    let mut camera = host::Camera::default();
    for keys in ["", "", "AWR\x14\x11", "DSF\x13\x12", "", "ADWSRF", ""] {
        let launches = camera.tick(keys.as_bytes(), 1. / 32., 17);
        for launch in launches {
            for arg in launch.args {
                check(launch.name, &arg.to_ne_bytes());
            }
            check("kernel", launch.name.as_bytes());
            for dim in launch.grid {
                check(launch.name, &dim.to_ne_bytes());
            }
        }
        let grid = (0..720)
            .step_by(16)
            .flat_map(|y| (0..1280).step_by(16).map(move |x| (x, y)));
        for (x, y) in std::iter::once((640, 360)).chain(grid) {
            let (ray, point) = camera.pick(&tree, x, y);
            for value in ray
                .direction
                .into_iter()
                .chain([ray.hit.t, ray.hit.u, ray.hit.v])
            {
                check("mouse ray", &value.to_ne_bytes());
            }
            check("primitive", &ray.hit.prim.to_ne_bytes());
            for value in point {
                check("hit position", &value.to_ne_bytes());
            }
        }
    }
    assert!(input.is_empty());
}
