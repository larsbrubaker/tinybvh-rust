use std::{
    collections::HashMap,
    sync::mpsc::{self, Receiver},
};
pub type Files = HashMap<&'static str, Vec<u8>>;
pub type Pending = Receiver<Result<Files, String>>;
pub const SPONZA: &str = "cryteksponza.bin";
pub const NOISE: &str = "blue_noise_128x128x8_2d.raw";
pub const PARTS: [&str; 9] = [
    SPONZA,
    "dragon.bin",
    "lucy.bin",
    "bunny.bin",
    "legocar.bin",
    "armadillo.bin",
    "xyzrgb_dragon.bin",
    "suzanne.bin",
    "head.bin",
];
pub const TREE: [&str; 7] = [
    "sky_15.hdr",
    "mangotree/scene.gltf",
    "mangotree/scene.bin",
    "mangotree/textures/Material.004_baseColor.png",
    "mangotree/textures/Material.002_baseColor.png",
    "mangotree/textures/Material.002_normal.png",
    "mangotree/textures/Material.001_baseColor.png",
];
pub const MODELS: &[(&str, &str)] = &[
    ("flake", "Sphere flake"),
    ("41909", "Spiral shell"),
    ("80105", "Roman lion"),
    ("40261", "Economic spiral"),
    ("1716279", "Sullivan · Stern"),
    ("45809", "Moon scan"),
    ("minimal", "01  Random triangles"),
    ("custom", "02  Spheres f32"),
    ("custom_double", "03  Spheres f64"),
    ("instancing", "04  Instances f32"),
    ("instancing_double", "05  Instances f64"),
    ("collide", "06  Collision"),
    ("minimal_gpu", "07  GPU batch"),
    ("cw_edges", "07a  CWBVH edges"),
    ("cw_transform", "07b  CWBVH transforms"),
    ("viewer", "08  Sponza heatmap"),
    ("renderer", "09  ASCII sphere flake"),
    ("raybundle", "10  Ray bundles"),
    ("minimal_amd", "11  AMD BOX32"),
    ("pt", "12  Path tracer"),
    ("voxel", "13  Voxel car"),
    ("xray", "14  Sponza leaf X-ray"),
    ("gpu2", "15  Dragon grid"),
    ("hair_curly", "16  Curly hair"),
    ("hair_straight", "16a  Straight hair"),
    ("foliage", "17  Mango tree"),
    ("foliage_raw", "17a  Unmasked leaves"),
    ("foliage_voxel", "17b  Mango voxels"),
    ("wavefront", "18  Sponza wavefront"),
    ("optimizer", "19  BVH optimizer"),
];
pub fn names(id: &str) -> &'static [&'static str] {
    match id {
        "41909" => &["41909.stl"],
        "80105" => &["80105.stl"],
        "40261" => &["40261.stl"],
        "1716279" => &["1716279.stl"],
        "45809" => &["45809.stl"],
        "custom" | "custom_double" | "collide" | "viewer" | "raybundle" | "xray" => &[SPONZA],
        "instancing" | "instancing_double" => &[SPONZA, "bunny.bin"],
        "pt" => &PARTS,
        "voxel" => &["voxels/legocar.bin"],
        "gpu2" => &["dragon.bin", NOISE],
        "hair_curly" => &["strands_S_curly.data"],
        "hair_straight" => &["strands_S_straight.data"],
        "foliage" | "foliage_raw" | "foliage_voxel" => &TREE,
        "wavefront" => &[SPONZA, NOISE],
        "optimizer" => &["suzanne.bin"],
        _ => &[],
    }
}
#[cfg(not(target_arch = "wasm32"))]
pub fn read(name: &str) -> Result<Vec<u8>, String> {
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = if name.ends_with(".stl") {
        "../site"
    } else {
        "../../cpp-reference/testdata"
    };
    let path = base.join(root).join(name);
    if name.ends_with(".stl") && !path.is_file() {
        use std::io::Read;
        let repo = if name == "1716279.stl" { 3 } else { 1 };
        let zip = base.join(format!(
            "../../../Thingi10K/meshes/Thingi10K-meshes-{repo}/meshes/{name}.zip"
        ));
        let f = std::fs::File::open(zip)
            .map_err(|_| format!("Run python3 demo/meshes.py to prepare {name}"))?;
        let mut archive = zip::ZipArchive::new(f).map_err(|e| e.to_string())?;
        let mut data = vec![];
        archive
            .by_name(name)
            .map_err(|e| e.to_string())?
            .take(50_000_085)
            .read_to_end(&mut data)
            .map_err(|e| e.to_string())?;
        return Ok(data);
    }
    std::fs::read(path).map_err(|e| format!("{name}: {e}"))
}
#[cfg(target_arch = "wasm32")]
async fn read(name: &str) -> Result<Vec<u8>, String> {
    use wasm_bindgen_futures::JsFuture;
    let url = if name.ends_with(".stl") || name == "suzanne.bin" || name == "sky-uv.bin.gz" {
        name.to_string()
    } else {
        format!("https://raw.githubusercontent.com/jbikker/tinybvh/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/testdata/{name}")
    };
    let error = |_| format!("Unable to load {name}");
    let response: web_sys::Response =
        JsFuture::from(web_sys::window().unwrap().fetch_with_str(&url))
            .await
            .map_err(error)?
            .into();
    if !response.ok() {
        return Err(format!("{name}: HTTP {}", response.status()));
    }
    let bytes = JsFuture::from(response.array_buffer().map_err(error)?)
        .await
        .map_err(error)?;
    Ok(js_sys::Uint8Array::new(&bytes).to_vec())
}
pub fn request(id: &str) -> Pending {
    let (tx, rx) = mpsc::channel();
    let names = names(id);
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::spawn(move || {
        let _ = tx.send(names.iter().map(|&name| Ok((name, read(name)?))).collect());
    });
    #[cfg(target_arch = "wasm32")]
    wasm_bindgen_futures::spawn_local(async move {
        let mut data = Files::new();
        if names == TREE {
            match read("sky-uv.bin.gz").await {
                Ok(bytes) => {
                    data.insert("sky-uv.bin.gz", bytes);
                }
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return;
                }
            }
        }
        for &name in names {
            match read(name).await {
                Ok(bytes) => {
                    data.insert(name, bytes);
                }
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return;
                }
            }
        }
        let _ = tx.send(Ok(data));
    });
    rx
}
