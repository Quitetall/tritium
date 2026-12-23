use super::*;
use tritium_train::{Eat, Optimizer};

fn gradient(rng: &mut Random, t: usize) -> f32 {
    if t <= 16 {
        ((rng.next() % 65537) as i32 - 32768) as f32 / 4096.
    } else {
        let f = f32::from_bits(rng.next());
        if f.is_finite() { f } else { 0. }
    }
}

pub(super) fn run(d: &Driver, reference: &str, candidate: &str, pairs: usize) -> Result<()> {
    let f = [
        d.function(reference, "eat_step")?,
        d.function(candidate, "eat_step")?,
    ];
    let s = &d.stream;
    let mut w = s.alloc_zeros::<f32>(MAX + 2)?;
    let mut g = s.alloc_zeros::<f32>(MAX + 2)?;
    let mut r = s.alloc_zeros::<i32>(MAX + 2)?;
    let edge = [0, 32767, 32768, -32767, -32768, i32::MAX, i32::MIN];
    let tiny = f32::from_bits(1);
    let special = [
        0.,
        -0.,
        tiny,
        -tiny,
        1.,
        -1.,
        f32::MAX,
        -f32::MAX,
        0.5,
        -0.5,
    ];
    let rates = [0., 0.001, 1. / 512., 0.125, 1., tiny, f32::MAX, 0.01];
    println!("n,pair,first,batch,reference_us,oxide_us");
    for n in SIZES {
        let steps = if n <= 65536 { 32 } else { 2 };
        let count = n as i32;
        for kernel in &f {
            let mut rng = Random::new(4090);
            let mut weights = vec![0f32; n + 2];
            let mut state = vec![0i32; n + 2];
            let mut grad = vec![0f32; n + 2];
            for i in 0..n + 2 {
                weights[i] = (rng.next() % 3) as f32 - 1.;
                state[i] = (rng.next() % 65536) as i32 - 32768;
            }
            for i in 1..=n.min(70) {
                weights[i] = 0.;
                state[i] = edge[(i - 1) % 7];
            }
            s.memcpy_htod(&weights, &mut w)?;
            s.memcpy_htod(&state, &mut r)?;
            let mut carry = state[1..n + 1].to_vec();
            for t in 1..=steps {
                let lr = match t {
                    1 => 0.001,
                    2..=24 => 0.125,
                    _ => rates[t - 25],
                };
                let optimizer = Eat::new(lr);
                let units = optimizer.units_per_gradient();
                for v in &mut grad {
                    *v = gradient(&mut rng, t);
                }
                for i in 1..=n.min(70) {
                    grad[i] = special[((i - 1) / 7 + t - 1) % 10];
                }
                s.memcpy_htod(&grad, &mut g)?;
                s.synchronize()?;
                if n != 0 {
                    let mut dw = w.slice_mut(1..=n);
                    let dg = g.slice(1..=n);
                    let mut dr = r.slice_mut(1..=n);
                    // SAFETY: the three disjoint ranges have n initialized
                    // values, ternary weights and finite gradients.
                    unsafe {
                        s.launch_builder(kernel)
                            .arg(&mut dw)
                            .arg(&dg)
                            .arg(&mut dr)
                            .arg(&count)
                            .arg(&units)
                            .launch(config(n))?;
                    }
                }
                optimizer.step(
                    t as u64,
                    &mut weights[1..n + 1],
                    &grad[1..n + 1],
                    &mut carry,
                );
                state[1..n + 1].copy_from_slice(&carry);
                let got_w = s.clone_dtoh(&w.slice(..n + 2))?;
                let got_r = s.clone_dtoh(&r.slice(..n + 2))?;
                let got_g = s.clone_dtoh(&g.slice(..n + 2))?;
                s.synchronize()?;
                for i in 0..n + 2 {
                    ensure!(
                        got_w[i].to_bits() == weights[i].to_bits(),
                        "weight n={n} t={t} index={i}"
                    );
                    ensure!(got_r[i] == state[i], "residual n={n} t={t} index={i}");
                    ensure!(
                        got_g[i].to_bits() == grad[i].to_bits(),
                        "gradient n={n} t={t} index={i}"
                    );
                }
            }
        }
        eprintln!("n={n} steps={steps} parity PASS");
        if pairs == 0 || n < 256 || !n.is_power_of_two() {
            continue;
        }
        let mut rng = Random::new(42);
        let gradients: Vec<_> = (0..n).map(|_| gradient(&mut rng, 1)).collect();
        s.memcpy_htod(&gradients, &mut g)?;
        s.synchronize()?;
        let opt = Eat::new(0.001);
        let units = opt.units_per_gradient();
        paired(n, pairs, |k, batch| {
            s.memset_zeros(&mut w.slice_mut(..n))?;
            s.memset_zeros(&mut r.slice_mut(..n))?;
            let elapsed = d.time(|| {
                for _ in 0..batch {
                    // SAFETY: initialized arrays, same bounds and ABI as above.
                    unsafe {
                        s.launch_builder(&f[k])
                            .arg(&mut w)
                            .arg(&g)
                            .arg(&mut r)
                            .arg(&count)
                            .arg(&units)
                            .launch(config(n))?;
                    }
                }
                Ok(())
            })?;
            let mut carry = vec![0];
            let mut expect = [0.];
            for t in 1..=batch {
                opt.step(t as u64, &mut expect, &gradients[n - 1..], &mut carry);
            }
            let actual = s.clone_dtoh(&w.slice(n - 1..n))?;
            let residual = s.clone_dtoh(&r.slice(n - 1..n))?;
            s.synchronize()?;
            ensure!(
                actual[0].to_bits() == expect[0].to_bits() && residual == carry,
                "timed optimizer mismatch"
            );
            Ok(elapsed)
        })?;
    }
    Ok(())
}
