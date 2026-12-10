//! Heap requests during the reference call only, not a physical-memory bound.
//!
//! Tracking is per thread: the calls under test are single-threaded, and a
//! process-wide flag also counted the test harness's own threads, which made
//! the exact-zero assertions flaky (900 stray bytes on one CI run).
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use tritium_core::{
    AdditiveAdjointSpan, AdditiveScaleVjpPlan, AdditiveView, AdditiveWeightVjpPlan, Trit,
    UniformPlan, accumulate_embed_scale_vjp, accumulate_embed_weight_vjp,
    accumulate_ternary_matmul_scale_vjp, accumulate_ternary_matmul_weight_vjp,
    project_additive_code_unit, reference_ternary_matmul_input_vjp,
};
use tritium_schema::{
    ADMITTED_LAWS, AdditiveLayout, Basis, PlaneAllocation, PlaneCodec, Transport,
};

struct Allocator;
std::thread_local! {
    // Const-initialised with no destructor, so reading it never allocates.
    static TRACK: Cell<bool> = const { Cell::new(false) };
}
static REQUESTED: AtomicUsize = AtomicUsize::new(0);

// SAFETY: all requests/pointers/layouts are forwarded unchanged to System.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: caller provides a valid allocation layout.
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() && TRACK.get() {
            REQUESTED.fetch_add(layout.size(), Ordering::Relaxed);
        }
        pointer
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: caller provides the original live pointer and layout.
        unsafe { System.dealloc(pointer, layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: caller provides the live pointer, original layout and new size.
        let output = unsafe { System.realloc(pointer, layout, size) };
        if !output.is_null() && TRACK.get() {
            REQUESTED.fetch_add(size, Ordering::Relaxed);
        }
        output
    }
}
#[global_allocator]
static ALLOCATOR: Allocator = Allocator;

fn measured<T>(call: impl FnOnce() -> T) -> (T, usize) {
    REQUESTED.store(0, Ordering::Relaxed);
    TRACK.set(true);
    let result = call();
    TRACK.set(false);
    (result, REQUESTED.load(Ordering::Relaxed))
}

#[test]
fn input_adjoint_uses_only_caller_buffers_at_small_and_large_shapes() {
    let (control, bytes) = measured(|| vec![7u8; 8192]);
    assert_eq!(std::hint::black_box(control)[0], 7);
    assert!(bytes >= 8192, "allocation tracking must be active");
    for rows in [1, 256] {
        let layout = AdditiveLayout {
            rows,
            cols: 256,
            tile: 256,
            group: 32,
            max_planes: 3,
            allocation: PlaneAllocation::Uniform,
            codec: PlaneCodec::D2,
            law: ADMITTED_LAWS[0].law,
            basis: Basis::SignedRht {
                block: 16,
                seed: 19,
                domain: 7,
            },
            transport: Transport::Raw,
        };
        let plan = UniformPlan::new(layout, 3).unwrap();
        let trits = vec![Trit::POS; plan.trit_count()];
        let scales = vec![0.5; plan.scale_count()];
        let view = AdditiveView::new(layout, 3, &trits, &scales)
            .unwrap()
            .bind_matmul();
        let gradients = vec![0.25; 2 * rows as usize];
        let mut scratch = vec![0.0; 256];
        let mut output = vec![0.0; 512];
        let (result, bytes) = measured(|| {
            reference_ternary_matmul_input_vjp(&gradients, &view, 2, &mut scratch, &mut output)
        });
        assert_eq!(result, Ok(()));
        assert_eq!(bytes, 0);
        assert!(output.iter().all(|v| v.is_finite()));
        eprintln!("INPUT_ADJOINT_HEAP_REQUESTS rows={rows} cols=256 batch=2 bytes={bytes}");

        let raw = AdditiveView::new(layout, 3, &trits, &scales).unwrap();
        let activations = vec![0.125; 512];
        let mut scale_gradients = vec![0.0; scales.len()];
        let (result, bytes) = measured(|| {
            accumulate_ternary_matmul_scale_vjp(
                &activations,
                &raw.bind_matmul(),
                &gradients,
                2,
                &mut scratch,
                &mut scale_gradients,
            )
        });
        assert_eq!(result, Ok(()));
        assert_eq!(bytes, 0);
        eprintln!("MATMUL_SCALE_ADJOINT_HEAP_REQUESTS rows={rows} cols=256 batch=2 bytes={bytes}");
        let ids = [rows as usize - 1, 0, rows as usize - 1];
        let embedding_gradients = vec![0.25; 768];
        let (result, bytes) = measured(|| {
            accumulate_embed_scale_vjp(
                &raw.bind_gather(),
                &ids,
                &embedding_gradients,
                &mut scratch,
                &mut scale_gradients,
            )
        });
        assert_eq!(result, Ok(()));
        assert_eq!(bytes, 0);
        assert!(scale_gradients.iter().all(|v| v.is_finite()));
        eprintln!(
            "EMBED_SCALE_ADJOINT_HEAP_REQUESTS rows={rows} cols=256 occurrences=3 bytes={bytes}"
        );
        let mut candidate = trits.clone();
        let mut weight_gradients = vec![0.0; rows as usize * 256];
        let (result, bytes) = measured(|| {
            accumulate_ternary_matmul_weight_vjp(
                &activations,
                &raw.bind_matmul(),
                &gradients,
                2,
                &mut scratch,
                &mut weight_gradients,
            )
        });
        assert_eq!(result, Ok(()));
        assert_eq!(bytes, 0);
        let (result, bytes) = measured(|| {
            accumulate_embed_weight_vjp(
                &raw.bind_gather(),
                &ids,
                &embedding_gradients,
                &mut scratch,
                &mut weight_gradients,
            )
        });
        assert_eq!(result, Ok(()));
        assert_eq!(bytes, 0);
        assert!(weight_gradients.iter().all(|v| v.is_finite()));
        eprintln!("PRESENT_WEIGHT_ADJOINT_HEAP_REQUESTS rows={rows} cols=256 bytes={bytes}");
        let scale_plan = AdditiveScaleVjpPlan::from_uniform(plan);
        let weight_plan = AdditiveWeightVjpPlan::from(scale_plan);
        let mut scale_span = vec![0.0; scale_plan.stored_scale_count().min(17)];
        let scale_start = scale_plan.stored_scale_count() - scale_span.len();
        let mut weight_span = vec![0.0; 17];
        let weight_start = weight_plan.present_weight_count() - weight_span.len();
        let (result, bytes) = measured(|| {
            scale_plan.matmul_span(
                &activations,
                &gradients,
                2,
                &mut scratch,
                AdditiveAdjointSpan::new(scale_start, &mut scale_span),
                |_, i| trits[i],
            )
        });
        assert_eq!(result, Ok(()));
        assert_eq!(bytes, 0);
        let (result, bytes) = measured(|| {
            scale_plan.embed_span(
                &ids,
                &embedding_gradients,
                &mut scratch,
                AdditiveAdjointSpan::new(scale_start, &mut scale_span),
                |_, i| trits[i],
            )
        });
        assert_eq!(result, Ok(()));
        assert_eq!(bytes, 0);
        let (result, bytes) = measured(|| {
            weight_plan.matmul_span(
                &activations,
                &gradients,
                2,
                &mut scratch,
                AdditiveAdjointSpan::new(weight_start, &mut weight_span),
            )
        });
        assert_eq!(result, Ok(()));
        assert_eq!(bytes, 0);
        let (result, bytes) = measured(|| {
            weight_plan.embed_span(
                &ids,
                &embedding_gradients,
                &mut scratch,
                AdditiveAdjointSpan::new(weight_start, &mut weight_span),
            )
        });
        assert_eq!(result, Ok(()));
        assert_eq!(bytes, 0);
        eprintln!("OWNER_ADJOINT_SPAN_HEAP_REQUESTS rows={rows} bytes=0");
        let (result, bytes) =
            measured(|| project_additive_code_unit(raw, 0, &[0.0], None, &mut candidate));
        assert!(result.unwrap().changed);
        assert_eq!(bytes, 0);
        eprintln!("DENSE_CODE_PROJECTION_HEAP_REQUESTS rows={rows} cols=256 bytes={bytes}");
        let sparse_trits: Vec<_> = (0..trits.len())
            .map(|i| if i % 4 == 0 { Trit::ZERO } else { Trit::POS })
            .collect();
        let sparse = AdditiveView::new(
            AdditiveLayout {
                codec: PlaneCodec::S34,
                ..layout
            },
            3,
            &sparse_trits,
            &scales,
        )
        .unwrap();
        let (result, bytes) = measured(|| {
            project_additive_code_unit(sparse, 0, &[0.5, 0.0, 0.5, 0.5], None, &mut candidate)
        });
        assert!(result.unwrap().changed);
        assert_eq!(bytes, 0);
        eprintln!("SPARSE_CODE_PROJECTION_HEAP_REQUESTS rows={rows} cols=256 bytes={bytes}");
    }
}
