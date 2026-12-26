//! Host-only producer/consumer selection checks. No driver probing.
#[path = "../target_policy.rs"]
mod policy;

#[test]
fn virtual_isa_is_supported_across_the_whole_fleet() {
    for (caps, expected) in [
        ("8.9\n8.9\n", "sm_89"),
        ("89", "sm_89"),
        ("7.5", "sm_75"),
        ("8.9\n7.5\n12.0", "sm_75"),
        ("90\n89", "sm_80"),
        ("8.0\n8.6\n9.0\n10.0", "sm_80"),
        ("120", "sm_80"),
    ] {
        assert_eq!(policy::for_capabilities(caps), Some(expected), "{caps:?}");
    }
}

#[test]
fn no_target_is_inferred_from_malformed_or_unsupported_inputs() {
    for caps in [
        "", "70", "7.4", "8.9\n6.0", "8.9\nN/A", "sm_89", "8.9.0", "8.90", "9999", "7.", "-1",
    ] {
        assert_eq!(policy::for_capabilities(caps), None, "{caps:?}");
    }
}

#[test]
fn all_image_destinations_are_distinct() {
    use std::collections::BTreeSet;
    let outputs: BTreeSet<_> = tritium_cuda_kernels::MODULES
        .lines()
        .map(|l| policy::embedded_name(l.split_once(' ').unwrap().0))
        .collect();
    assert_eq!(outputs.len(), 17);
    assert_eq!(policy::embedded_name("general"), "decode");
    assert_eq!(policy::embedded_name("decode"), "pilot");
    assert_eq!(policy::embedded_name("qualification"), "qualification");
}
