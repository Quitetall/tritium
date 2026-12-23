use super::*;

fn agrees(want: f32, got: f32, guard: bool) -> bool {
    want.to_bits() == got.to_bits() || (!guard && want.is_nan() && got.is_nan())
}

pub(super) fn run(d: &Driver, reference: &str, candidate: &str, pairs: usize) -> Result<()> {
    let functions = [
        d.function(reference, "residual_add_f32")?,
        d.function(candidate, "residual_add_f32")?,
    ];
    let s = &d.stream;
    let mut rng = Random::new(4090);
    let mut a = Vec::with_capacity(MAX + 2);
    let mut b = Vec::with_capacity(MAX + 2);
    for _ in 0..MAX + 2 {
        a.push(f32::from_bits(rng.next()));
        b.push(f32::from_bits(rng.next()));
    }
    let tiny = f32::from_bits(1);
    let edges = [
        -0.,
        0.,
        tiny,
        -tiny,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MAX,
    ];
    for i in 0..64 {
        a[i + 1] = edges[i / 8];
        b[i + 1] = edges[i % 8];
    }
    let mut x = s.alloc_zeros::<f32>(MAX + 2)?;
    let mut y = s.alloc_zeros::<f32>(MAX + 2)?;
    println!("n,pair,first,batch,reference_us,oxide_us");
    for n in SIZES {
        let count = n as i32;
        let len = n + 2;
        for f in &functions {
            s.memcpy_htod(&a[..len], &mut x)?;
            s.memcpy_htod(&b[..len], &mut y)?;
            s.synchronize()?;
            if n > 0 {
                let mut u = x.slice_mut(1..=n);
                let v = y.slice(1..=n);
                // SAFETY: disjoint buffers and the checked residual ABI.
                unsafe {
                    s.launch_builder(f)
                        .arg(&mut u)
                        .arg(&v)
                        .arg(&count)
                        .launch(config(n))?;
                }
            }
            let observed = s.clone_dtoh(&x.slice(..len))?;
            let source = s.clone_dtoh(&y.slice(..len))?;
            s.synchronize()?;
            for i in 0..len {
                let guard = i == 0 || i == n + 1;
                let want = if guard { a[i] } else { a[i] + b[i] };
                ensure!(
                    agrees(want, observed[i], guard),
                    "residual n={n} index={i} expected {:08x} got {:08x}",
                    want.to_bits(),
                    observed[i].to_bits()
                );
                ensure!(
                    source[i].to_bits() == b[i].to_bits(),
                    "changed source n={n} index={i}"
                );
            }
        }
        eprintln!("n={n} parity PASS");
        if pairs > 0 && n >= 256 && n.is_power_of_two() {
            s.memcpy_htod(&vec![1.0f32; n], &mut y)?;
            s.synchronize()?;
        }
        paired(n, pairs, |k, batch| {
            s.memset_zeros(&mut x.slice_mut(..n))?;
            let elapsed = d.time(|| {
                for _ in 0..batch {
                    // SAFETY: aligned buffers contain at least count elements.
                    unsafe {
                        s.launch_builder(&functions[k])
                            .arg(&mut x)
                            .arg(&y)
                            .arg(&count)
                            .launch(config(n))?;
                    }
                }
                Ok(())
            })?;
            let last = s.clone_dtoh(&x.slice(n - 1..n))?;
            s.synchronize()?;
            ensure!(last[0] == batch as f32, "timed residual mismatch");
            Ok(elapsed)
        })?;
    }
    Ok(())
}

#[test]
fn nan_class_applies_only_inside_writes() {
    assert!(agrees(f32::NAN, -f32::NAN, false));
    assert!(!agrees(f32::NAN, -f32::NAN, true));
    assert!(!agrees(0., -0., false));
}
