use std::{fmt::Write, fs, path::Path};

// Each image has asymmetric rows and color channels. File alpha deliberately
// disagrees with the RGB cutout threshold in tiny_bvh_gltf.cpp.
pub fn fixture(data: &Path, source: &str, options: bool) -> String {
    fs::create_dir_all(data).unwrap();
    // All 13 options understood by the pinned tinyobj parser. TinyScene
    // ignores their values, including -bm in favor of bump_height. A
    // second map_Kd with no filename leaves the previous diffuse map set.
    let maps = if options {
        "map_Kd -blendu off -blendv on -clamp on -boost 2.5 cut.tga
norm -type sphere -imfchan g -texres 64 normal.tga
map_bump -bm 1 ignored.pgm
newmtl raised
map_Kd -o -1 2 -3 -s 3 2 1 -t 1 2 3 color.ppm
map_Bump -bm 7.25 -mm 0.5 0.6 relief.pgm
bump_height 2.25
newmtl bitmap
map_Kd -colorspace\tsRGB tile.bmp
map_Kd -o 1 2 missing.ppm
"
    } else {
        "map_Kd cut.tga
norm normal.tga
newmtl raised
map_Kd color.ppm
bump relief.pgm
bump_height 2.25
newmtl bitmap
map_Kd tile.bmp
"
    };
    fs::write(
        data.join("surface.mtl"),
        format!("newmtl plain\nKd 0.125 0.25 0.875\nd 0.1\nnewmtl masked\n{maps}"),
    )
    .unwrap();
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
