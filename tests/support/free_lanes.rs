use super::take;
use tinybvh_rust::{double, math};

pub(super) fn compare(data: &mut &[u8]) {
    for i in 0..4096 {
        let mut bytes = take::<80>(data);
        let start = 1 + i % 8;
        let lane = (i / 8) % 16;
        let word = u32::from_ne_bytes(take(data));
        let signed = i32::from_ne_bytes(word.to_ne_bytes());
        assert_eq!(f32::from_bits(word).to_ne_bytes(), take(data));
        assert_eq!(f32::from_bits(signed as u32).to_ne_bytes(), take(data));
        let buf = &bytes[start..start + 64];
        let f = math::get_lane(buf, lane).unwrap();
        assert_eq!(f.to_ne_bytes(), take(data));
        assert_eq!(f.to_bits().to_ne_bytes(), take(data));
        assert_eq!((f.to_bits() as i32).to_ne_bytes(), take(data));
        assert_eq!(
            math::get_lane_u(buf, lane).unwrap().to_ne_bytes(),
            take(data)
        );
        let wide = |b: &[u8]| {
            double::math::get_lane(&b[start..start + 64], lane / 2)
                .unwrap()
                .to_bits()
        };
        assert_eq!(wide(&bytes).to_ne_bytes(), take(data));
        assert!(math::set_lane(
            &mut bytes[start..start + 64],
            lane,
            f32::from_bits(word)
        ));
        assert_eq!(bytes, take(data), "float write {i}");
        assert!(math::set_lane_u(
            &mut bytes[start..start + 64],
            lane ^ 1,
            !word
        ));
        assert_eq!(bytes, take(data), "integer write {i}");
        assert_eq!(wide(&bytes).to_ne_bytes(), take(data));
    }
}

#[test]
fn incomplete_or_overflowing_lanes_leave_bytes_untouched() {
    let mut bytes = [0x55; 72];
    for n in 0..=bytes.len() {
        for lane in [n / 4, usize::MAX / 4, usize::MAX / 4 + 1, usize::MAX] {
            assert_eq!(math::get_lane(&bytes[..n], lane), None);
            assert_eq!(math::get_lane_u(&bytes[..n], lane), None);
            assert!(!math::set_lane(&mut bytes[..n], lane, 0.));
            assert!(!math::set_lane_u(&mut bytes[..n], lane, 0));
        }
        for lane in [n / 8, usize::MAX / 8, usize::MAX / 8 + 1, usize::MAX] {
            assert_eq!(double::math::get_lane(&bytes[..n], lane), None);
        }
        assert_eq!(bytes, [0x55; 72]);
    }
}
