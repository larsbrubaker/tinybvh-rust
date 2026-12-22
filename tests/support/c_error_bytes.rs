use super::read;
use std::sync::{Arc, Mutex};
use tinybvh_rust::c_api::*;

fn record(input: &mut &[u8], code: i32, bytes: &[u8]) {
    assert_eq!(i32::from_ne_bytes(read(input)), code);
    let n = input.iter().position(|&x| x == 0).unwrap();
    assert_eq!(bytes.len(), n, "diagnostic size");
    assert_eq!(&input[..n], bytes);
    *input = &input[n + 1..];
}

pub(super) fn check(input: &mut &[u8]) {
    let events = Arc::new(Mutex::new(Vec::new()));
    let log = events.clone();
    assert!(set_error_callback(Some(Arc::new(move |code, text| {
        assert_eq!(text, last_error());
        log.lock().unwrap().push((code, last_error_bytes()));
    })))
    .is_none());
    let failure = |input: &mut &[u8], result: Result<(), Code>| {
        assert_eq!(result, Err(Code::Io));
        let (code, bytes) = events.lock().unwrap().pop().unwrap();
        record(input, code as i32, &bytes);
        record(input, Code::Io as i32, &last_error_bytes());
    };
    macro_rules! exercise {
        ($handle:ty,$layout:expr,$ray:ty) => {{
            let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
            let mut h = <$handle>::new($layout as i32).unwrap();
            h.build(&mesh, Quality::Default).unwrap();
            for pad in 0..4 {
                let mut name =
                    std::ffi::OsString::from(format!("{}/{}", "x".repeat(300), "x".repeat(pad)));
                if pad == 3 {
                    #[cfg(unix)]
                    {
                        use std::os::unix::ffi::OsStrExt;
                        name.push(std::ffi::OsStr::from_bytes(&[0xff]));
                    }
                    #[cfg(not(unix))]
                    continue;
                } else {
                    name.push("€".repeat(100));
                }
                failure(input, h.load(&name, None));
                failure(input, h.save(&name));
                let mut ray = <$ray>::new([0.25, 0.25, 2.], [0., 0., -1.], 4.);
                record(input, h.intersect(&mut ray).unwrap(), &last_error_bytes());
                assert_eq!(ray.hit.t, 2.);
                assert_eq!(ray.hit.t.to_ne_bytes(), read(input));
            }
        }};
    }
    exercise!(SingleHandle, Layout::Bvh, tinybvh_rust::Ray);
    exercise!(DoubleHandle, Layout::Double, tinybvh_rust::double::Ray);
    assert!(events.lock().unwrap().is_empty());
    assert!(set_error_callback(None).is_some());
}
