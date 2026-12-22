//! Fixed salt/cost@6 shift 3 research arm. No cached trit or master array.
//! Also compiled into the experimental Oxide device crate.
pub(crate) const INPUTS: usize = 784;
pub(crate) const HIDDEN: usize = 128;
pub(crate) const OUTPUTS: usize = 10;
pub(crate) const SPLIT: usize = INPUTS * HIDDEN;
pub(crate) const COUNT: usize = SPLIT + OUTPUTS * HIDDEN;

#[inline(always)]
fn trit(bank: i32) -> i32 {
    (bank >= 256) as i32 - (bank <= -256) as i32
}

#[inline(always)]
fn coarse(pair: u32) -> i32 {
    pair as i16 as i32
}

#[inline(always)]
fn fine(pair: u32) -> i32 {
    (pair as i32) >> 16
}

#[inline(always)]
pub(crate) fn weight(pair: u32) -> i32 {
    3 * trit(coarse(pair)) + trit(fine(pair))
}

#[inline(always)]
pub(crate) fn activation(raw: i32) -> i32 {
    raw.max(0) / 768
}

#[inline(always)]
fn update(bank: i32, credit: i64, shift: u32) -> u32 {
    // The original finite rule rounds in signed credit units, then clamps.
    // A transition halves the distance to the new center. Each of the three
    // threshold regions is convex and contains its center, so reconstructing
    // from the retained evidence recovers exactly the same next trit.
    let step = (credit + (1_i64 << (shift - 1))) >> shift;
    let amount = (bank as i64 - step).clamp(-32767, 32767) as i32;
    let next = trit(amount);
    let value = if next == trit(bank) {
        amount
    } else {
        let center = 512 * next;
        center + (amount - center) / 2
    };
    value as u16 as u32
}

#[inline(always)]
fn hidden_credit(bank: i32, raw: i32, delta: i32, linear: i32, square: i32) -> i64 {
    let active = activation(raw);
    let rem = raw - 768 * active;
    let plus = if rem + delta >= 768 {
        linear + square
    } else {
        0
    };
    let minus = if active != 0 && rem < delta {
        linear - square
    } else {
        0
    };
    let slope = match trit(bank) {
        -1 => 2 * i64::from(plus),
        1 => 2 * i64::from(minus),
        _ => i64::from(plus) + i64::from(minus),
    };
    slope * 16 / 9
}

#[inline(always)]
pub(crate) fn hidden(pair: u32, pixel: u8, raw: i32, linear: i32, square: i32) -> u32 {
    let d = i32::from(pixel);
    let a = coarse(pair);
    let b = fine(pair);
    let x = hidden_credit(a, raw, 3 * d, linear, square);
    let y = hidden_credit(b, raw, d, linear, square);
    update(a, x, 10) | (update(b, y, 11) << 16)
}

#[inline(always)]
fn output_credit(bank: i32, delta: i32, error: i32) -> i64 {
    let change = i64::from(delta);
    (2 * i64::from(error) - i64::from(trit(bank)) * change) * change * 32 / 9
}

#[inline(always)]
pub(crate) fn output(pair: u32, raw: i32, error: i32) -> u32 {
    let h = activation(raw);
    let a = coarse(pair);
    let b = fine(pair);
    let x = output_credit(a, 3 * h, error);
    let y = output_credit(b, h, error);
    update(a, x, 10) | (update(b, y, 11) << 16)
}
