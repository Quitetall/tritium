//! Upload of a SALT V2 B3 tensor whose rows carry different plane counts, from
//! its already-packed payload: the Qwen4 routed-expert stack with per-expert extra
//! planes (`tritium_format::expert_extra_planes`).
//!
//! The row-stream kernels find each row's plane-tiles through the allocation map
//! and the rank prefixes, so a ragged tensor runs on exactly the kernels a uniform
//! one does (`salt_v2_stream_f32_experts`, `salt_v2_stream_rows_experts`, ...);
//! only the upload differs from [`CudaBackend::upload_salt_v2_b3_uniform`].

use tritium_format::expert_extra_planes::RaggedB3Index;

use super::*;

impl CudaBackend {
    /// Upload a `[row_planes.len(), columns]` SALT V2 B3 tensor of full 256-column
    /// tiles in which every tile of row `r` carries `row_planes[r]` planes, from its
    /// packed resident payload (52 B3 bytes per plane-tile, tiles row-major, a
    /// tile's planes in order) and scale bits (two f16 per plane-tile), as
    /// `tritium_format::expert_extra_planes::pack_expert_b3_into` and
    /// `tritium_format::multiplane_d2::pack_d2_planes_b3_into` write them.
    ///
    /// The result is the tensor [`Self::upload_salt_v2`] builds from a
    /// `SaltV2Tensor` of those tiles, byte for byte (allocation map, rank
    /// prefixes, terminal map bits and allocation receipt); with every row at the
    /// same count it is [`Self::upload_salt_v2_b3_uniform`]'s tensor.
    ///
    /// # Errors
    /// Rejects no rows, columns that are not whole tiles, a row plane count outside
    /// `1..=3`, buffers of the wrong length, a shape past the u32 kernel ABI, or a
    /// device allocation failure.
    pub fn upload_salt_v2_b3_row_planes(
        &self,
        columns: usize,
        row_planes: &[u8],
        payload: &[u8],
        scale_bits: &[u16],
    ) -> Result<SaltV2ResidentTensor, BackendError> {
        let invalid = |message: String| BackendError::InvalidInput(message);
        let rows = row_planes.len();
        if rows == 0 {
            return Err(invalid("ragged SALT V2 tensor has no rows".into()));
        }
        let index = RaggedB3Index::new(columns, row_planes)
            .map_err(|error| invalid(format!("ragged SALT V2 tensor {rows}x{columns}: {error}")))?;
        let planned = SaltV2IndexedRuntimeLedger::for_full_tiles(
            index.tiles as u64,
            index.present_planes as u64,
            SaltV2Codec::B3,
        )
        .map_err(|error| invalid(format!("ragged SALT V2 plan: {error}")))?;
        if payload.len() as u64 != planned.payload_bytes()
            || scale_bits.len() as u64 * 2 != planned.scale_bytes()
        {
            return Err(invalid(format!(
                "ragged SALT V2 buffers are {} payload / {} scale bytes, expected {} / {}",
                payload.len(),
                scale_bits.len() * 2,
                planned.payload_bytes(),
                planned.scale_bytes()
            )));
        }
        if index.allocation_map_bytes as u64 != planned.allocation_map_bytes()
            || (index.index_metadata.len() - index.allocation_map_bytes) as u64
                != planned.rank_prefix_bytes()
        {
            return Err(invalid(
                "ragged SALT V2 index disagrees with its allocation plan".into(),
            ));
        }
        let to_u32 = |value: usize, field: &str| {
            u32::try_from(value)
                .map_err(|_| invalid(format!("SALT V2 {field} exceeds the u32 kernel ABI")))
        };
        to_u32(rows, "row count")?;
        to_u32(columns, "column count")?;
        let allocation_map_bytes = to_u32(index.allocation_map_bytes, "allocation map bytes")?;
        let rank_prefix_count = to_u32(index.rank_prefix_count, "rank prefix count")?;
        let receipt = SaltV2ResidentAllocationReceipt::new(SaltV2Codec::B3, planned);
        let d_payload = self
            .stream
            .clone_htod(payload)
            .map_err(|error| alloc_or_backend("upload SALT V2 payload", &error, payload.len()))?;
        let d_scales = self.stream.clone_htod(scale_bits).map_err(|error| {
            alloc_or_backend("upload SALT V2 scales", &error, scale_bits.len() * 2)
        })?;
        let d_index_metadata = if index.index_metadata.is_empty() {
            None
        } else {
            Some(
                self.stream
                    .clone_htod(&index.index_metadata)
                    .map_err(|error| {
                        alloc_or_backend(
                            "upload SALT V2 compact index",
                            &error,
                            index.index_metadata.len(),
                        )
                    })?,
            )
        };
        Ok(SaltV2ResidentTensor {
            stream: Arc::clone(&self.stream),
            payload: d_payload,
            scales: d_scales,
            index_metadata: d_index_metadata,
            index_metadata_host: index.index_metadata,
            tensor_index: None,
            rows,
            columns,
            tile_count: index.tiles,
            plane_count: index.present_planes,
            codec_tag: 1,
            codec: SaltV2Codec::B3,
            scale_group_size: 128,
            allocation_map_bytes,
            rank_prefix_count,
            terminal_map_value: index.terminal_map_value,
            receipt,
        })
    }
}
