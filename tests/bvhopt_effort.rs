//! Compare every subset of explicit effort overrides across a complete climb.
#[path = "../examples/bvhopt.rs"]
mod tool;
use std::{fs, process::Command};
use tool::candidates::stage::{Effort, Profile, Schedule};

fn oracle() -> Vec<u8> {
    let src = fs::read_to_string("cpp-reference/tools/bvhopt.cpp").unwrap();
    let part = |a: &str, b: &str| {
        let tail = &src[src.find(a).unwrap()..];
        &tail[..tail.find(b).unwrap()]
    };
    let path = format!("target/bvhopt-effort-{}", std::process::id());
    let code = [
        "#include <cstdint>\n#include <cstdio>\n#include \"tiny_bvh.h\"\n",
        part("enum ProfileLevel", "static const char* g_profileName"),
        part("static const uint32_t MAX_DEPTH =", ";"),
        ";\nstruct Optimizer {\n",
        part("struct Settings\n", "Optimizer( tinybvh::BVH_Verbose&"),
        "};\n",
        part("struct EffortSet", "// cost model calibration"),
        r#"
int main() {
    for (unsigned mask = 0; mask < 512; ++mask) {
        EffortSet user{bool(mask&1), bool(mask&2), bool(mask&4), bool(mask&8),
            bool(mask&16), bool(mask&32), bool(mask&64), bool(mask&128), bool(mask&256)};
        Optimizer::Settings s;
        s.rounds=5; s.reinsertIters=22; s.treeletSweeps=0;
        s.treeletSize=4; s.treeletSizeTop=6; s.exactBottomSize=8;
        s.rebuildSubtrees=2; s.rebuildAttempts=3; s.agglomSize=16; s.anneal=0.125f;
        for (unsigned r=0; r<=PROF_EXTREME; ++r) {
            ApplyProfileRung(s,r,user);
            uint32_t words[]={s.rounds,s.reinsertIters,s.treeletSweeps,s.treeletSize,
                s.treeletSizeTop,s.exactBottomSize,s.rebuildSubtrees,s.rebuildAttempts,s.agglomSize};
            fwrite(words,sizeof(words),1,stdout);
            fwrite(&s.anneal,sizeof(float),1,stdout);
        }
    }
}
"#,
    ].concat();
    let source = format!("{path}.cpp");
    fs::write(&source, code).unwrap();
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(["-std=c++17", "-Icpp-reference", &source, "-o", &path])
            .status()
            .unwrap()
            .success()
    );
    let result = Command::new(&path).output().unwrap();
    fs::remove_file(path).unwrap();
    fs::remove_file(source).unwrap();
    assert!(result.status.success());
    result.stdout
}

#[test]
fn overrides() {
    let bytes = oracle();
    let mut words = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_ne_bytes(*w));
    for mask in 0u32..512 {
        let given = |bit: u32| mask & (1u32 << bit) != 0;
        let user = Effort {
            rounds: given(0).then_some(5),
            reinsert: given(1).then_some(22),
            sweeps: given(2).then_some(0),
            sizes: given(3).then_some((4, 6)),
            exact: given(4).then_some(8),
            rebuild: given(5).then_some(2),
            attempts: given(6).then_some(3),
            agglom: given(7).then_some(16),
            anneal: given(8).then_some(0.125),
        };
        let mut s = Schedule::default();
        // Fast and HQ inherit the incoming attempt count even if the flag was absent.
        s.rebuild.attempts = 3;
        for rung in [Profile::Fast, Profile::Hq, Profile::Extreme] {
            user.apply(&mut s, Some(rung));
            let expected: [u32; 10] = std::array::from_fn(|_| words.next().unwrap());
            assert_eq!(
                [
                    s.rounds,
                    s.reinsert,
                    s.sweeps,
                    s.sizes.0 as u32,
                    s.sizes.1 as u32,
                    s.exact as u32,
                    s.rebuild.limit as u32,
                    s.rebuild.attempts,
                    s.agglom as u32,
                    s.anneal.to_bits()
                ],
                expected,
                "mask {mask} {rung:?}"
            );
        }
    }
    assert_eq!(words.len(), 0);
}
