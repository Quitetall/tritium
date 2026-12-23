//! Side by side comparison. Both modules come from git show, same rustc.
#![allow(dead_code)]
#[path = "after.rs"]
mod new;
#[path = "before.rs"]
mod old;
use std::{
    env,
    fs::File,
    hint::black_box,
    io::{Read, Seek, SeekFrom},
    time::Instant,
};

fn read(f: &mut File, at: u64, n: usize) -> Vec<u8> {
    let mut v = vec![0; n];
    f.seek(SeekFrom::Start(at)).unwrap();
    f.read_exact(&mut v).unwrap();
    v
}
fn main() {
    let args: Vec<_> = env::args().collect();
    let mut f = File::open(&args[1]).unwrap();
    let at: u64 = args[2].parse().unwrap();
    let sep: u64 = args[3].parse().unwrap();
    let sat: u64 = args[4].parse().unwrap();
    let ssep: u64 = args[5].parse().unwrap();
    let width: usize = args[6].parse().unwrap();
    let n = 16 * 1024 * 1024 / width;
    let mut a = read(&mut f, at, n * width / 4);
    a.extend(read(&mut f, at + sep, n * width / 4));
    let mut b = read(&mut f, sat, n * width / 64);
    b.extend(read(&mut f, sat + ssep, n * width / 64));
    let scales = b
        .as_chunks::<2>()
        .0
        .iter()
        .map(|v| u16::from_le_bytes(*v))
        .collect::<Vec<_>>();
    let shape = old::MultiplaneD2Shape::new(2, n, width).unwrap();
    let shape2 = new::MultiplaneD2Shape::new(2, n, width).unwrap();
    let mut payload = vec![0; shape.b3_payload_len(n)];
    let mut out = vec![0; shape.b3_scales_len(n)];
    let mut before = None;
    for rep in 0..14 {
        for i in 0..2 {
            let idx = (rep + i) % 2;
            payload.fill(0xff);
            out.fill(0xffff);
            let t = Instant::now();
            match idx {
                0 => old::pack_d2_planes_b3_into(
                    shape,
                    black_box(&a),
                    black_box(&scales),
                    0,
                    n,
                    &mut payload,
                    &mut out,
                )
                .unwrap(),
                _ => new::pack_d2_planes_b3_into(
                    shape2,
                    black_box(&a),
                    black_box(&scales),
                    0,
                    n,
                    &mut payload,
                    &mut out,
                )
                .unwrap(),
            }
            let nanos = t.elapsed().as_nanos();
            let (gold, mag) = before.get_or_insert_with(|| (payload.clone(), out.clone()));
            assert_eq!(payload.len(), gold.len());
            assert!(payload == *gold && out == *mag);
            println!(
                "{width},{n},{rep},{i},{idx},{nanos},{},{}",
                a.len() + b.len(),
                payload.len() + out.len() * 2
            );
        }
    }
}
