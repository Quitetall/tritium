//! A heterogeneous build must choose a virtual ISA supported by every device.
pub(crate) fn for_capabilities(caps: &str) -> Option<&'static str> {
    let mut floor = u16::MAX;
    let mut only_ada = true;
    for line in caps.lines() {
        let cap = line.trim();
        let value = if let Some((major, minor)) = cap.split_once('.') {
            if major.is_empty()
                || minor.len() != 1
                || !major
                    .bytes()
                    .chain(minor.bytes())
                    .all(|b| b.is_ascii_digit())
            {
                return None;
            }
            major
                .parse::<u16>()
                .ok()?
                .checked_mul(10)?
                .checked_add(minor.parse().ok()?)?
        } else {
            if !cap.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            cap.parse().ok()?
        };
        if !(75..=999).contains(&value) {
            return None;
        }
        floor = floor.min(value);
        only_ada &= value == 89;
    }
    match floor {
        75..=79 => Some("sm_75"),
        89 if only_ada => Some("sm_89"),
        80..=999 => Some("sm_80"),
        _ => None,
    }
}

pub(crate) fn embedded_name(module: &str) -> &str {
    match module {
        "semantic" => "semantic_additive",
        "tq" => "tq2_0_add",
        "imma" => "tq2_0_imma",
        "salt" => "salt_v2",
        "salt_mma" => "salt_v2_mma",
        "deltanet" => "qwen35_deltanet",
        "train" => "train_grad",
        "general" => "decode",
        "decode" => "pilot",
        "qwen4" => "qwen4_oxide",
        other => other,
    }
}
