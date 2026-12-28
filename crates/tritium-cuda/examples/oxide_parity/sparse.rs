//! Isolated probe for the experimental D2 block-sparse correction kernel.
use super::*;

fn reference(
    packed: &mut [u8],
    state: &mut [i8],
    grad: &[f32],
    blocks: &[u32],
    draws: &[f64],
    units: f64,
) {
    for (i, (&draw, r)) in draws.iter().zip(state).enumerate() {
        let j = blocks[i / 256] as usize * 256 + i % 256;
        let shift = (j % 4) * 2;
        let old = ((packed[j / 4] >> shift) & 3) as i32 - 1;
        let step = (grad[j] as f64 * units + draw).floor().clamp(-1024., 1024.) as i32;
        let latent = (old * 128 + i32::from(*r) - step).clamp(-255, 255);
        let next = i32::from(latent >= 64) - i32::from(latent <= -64);
        *r = (latent - next * 128) as i8;
        packed[j / 4] = (packed[j / 4] & !(3 << shift)) | (((next + 1) as u8) << shift);
    }
}

pub(super) fn run(d: &Driver, path: &str) -> Result<()> {
    let f = d.function(path, "sparse_carry8")?;
    let s = &d.stream;
    let mut rng = Random::new(31);
    for count in [1u32, 3, 4, 5, 41, 1014, 4056] {
        let blocks: Vec<_> = (0..count).rev().map(|i| i * 2).collect();
        let total = count as usize * 512;
        let mut packed = vec![0x55u8; total / 4];
        let mut state = vec![0i8; total / 2];
        let mut w = s.clone_htod(&packed)?;
        let mut r = s.clone_htod(&state)?;
        let ids = s.clone_htod(&blocks)?;
        for round in 0..6 {
            let grad: Vec<_> = (0..total)
                .map(|i| match (round, i % 8) {
                    (0, 0) => 0.5,
                    (0, 1) => -0.5,
                    (0, 2) => f32::MAX,
                    (0, 3) => f32::MIN,
                    _ => (rng.next() as i32) as f32 / 2147483648.,
                })
                .collect();
            let draws: Vec<_> = (0..state.len())
                .map(|_| f64::from(rng.next()) / 4294967296.)
                .collect();
            let units = if round == 0 { 128. } else { 32768. };
            let g = s.clone_htod(&grad)?;
            let u = s.clone_htod(&draws)?;
            // SAFETY: unique even block IDs address complete 256-element blocks;
            // one thread owns one packed byte and four compact residuals.
            // All allocations are distinct and live through synchronization.
            unsafe {
                s.launch_builder(&f)
                    .arg(&mut w)
                    .arg(&mut r)
                    .arg(&g)
                    .arg(&ids)
                    .arg(&u)
                    .arg(&count)
                    .arg(&units)
                    .launch(config(count as usize * 64))?;
            }
            s.synchronize()?;
            reference(&mut packed, &mut state, &grad, &blocks, &draws, units);
            ensure!(
                s.clone_dtoh(&w)? == packed && s.clone_dtoh(&r)? == state,
                "sparse carry mismatch at {count}/{round}"
            );
        }
        println!("checked {count} active blocks, 6 steps");
    }
    Ok(())
}
