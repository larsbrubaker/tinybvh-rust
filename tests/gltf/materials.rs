use std::{fmt::Write, fs, path::Path};

// Each image has asymmetric rows and color channels. File alpha deliberately
// disagrees with the RGB cutout threshold in tiny_bvh_gltf.cpp.
pub fn fixture(data: &Path, source: &str) -> String {
    fs::create_dir_all(data).unwrap();
    fs::write(data.join("surface.mtl"),"newmtl plain\nKd 0.125 0.25 0.875\nd 0.1\nnewmtl masked\nmap_Kd cut.tga\nnorm normal.tga\nnewmtl raised\nmap_Kd color.ppm\nbump relief.pgm\nbump_height 2.25\nnewmtl bitmap\nmap_Kd tile.bmp\n").unwrap();
    let mut cut = vec![0; 18];
    cut[2] = 10;
    cut[12] = 16;
    cut[14] = 16;
    cut[16] = 32;
    cut[17] = 40;
    let mut normal = cut.clone();
    normal[17] = 8;
    let mut color = b"P6\n16 16\n255\n".to_vec();
    let mut relief = b"P5\n16 16\n255\n".to_vec();
    let mut bitmap = vec![0; 54];
    bitmap[..2].copy_from_slice(b"BM");
    bitmap[2..6].copy_from_slice(&822u32.to_le_bytes());
    bitmap[10] = 54;
    bitmap[14] = 40;
    bitmap[18] = 16;
    bitmap[22] = 16;
    bitmap[26] = 1;
    bitmap[28] = 24;
    for y in 0..16u8 {
        cut.extend([0x83, 2, 2, 1, 255, 11]);
        normal.push(15);
        for x in 0..16u8 {
            if x >= 4 {
                if x < 8 {
                    cut.extend([1, 2, 3, 0]);
                } else {
                    cut.extend([x * 15, y * 12, x + y, 0]);
                }
            }
            normal.extend([x * 11, y * 14, 210 + x, 255]);
            color.extend([x * 13, y * 16, x + y]);
            relief.push((y * 16 + x).wrapping_mul(53));
            bitmap.extend([x * 10, y * 9, 250 - x]);
        }
    }
    for (name, bytes) in [
        ("cut.tga", cut),
        ("normal.tga", normal),
        ("color.ppm", color),
        ("relief.pgm", relief),
        ("tile.bmp", bitmap),
    ] {
        fs::write(data.join(name), bytes).unwrap();
    }
    let mut out = String::from("mtllib surface.mtl\n");
    let mut face = 0;
    for line in source.lines() {
        if line.starts_with("f ") {
            if face % 256 == 0 {
                writeln!(
                    out,
                    "usemtl {}",
                    ["plain", "masked", "raised", "bitmap"][(face / 256) % 4]
                )
                .unwrap();
            }
            face += 1;
        }
        writeln!(out, "{line}").unwrap();
    }
    // A ninth cutout lies behind the eight allowed intersections.
    // The wrapped U rounds to exactly one. The pin reads the next row.
    out.push_str("usemtl masked\nvt -0.000000001 0.5\n");
    for i in 0..9 {
        let x = i as f32 * 0.125;
        writeln!(
            out,
            "v {x} 12 6\nv {x} 14 6\nv {x} 13 8\nf -3/-1 -2/-1 -1/-1"
        )
        .unwrap();
    }
    out
}
