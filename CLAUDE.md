# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Status

**Complete for Main and Main 10, and for the range-extension
profiles in every chroma format up to 12 bits with every RExt coding tool.** Conformance
(`tools/conformance/`): JCT-VC HEVC_v1 147 / 147, JCT-VC-RExt 43 / 43 of
the vectors in supported formats. Byte-exact against FFmpeg on the in-tree
fixtures and the 6 Big Buck Bunny benchmark transcodes (720p / 1080p,
8-bit and 10-bit); the RExt HM fixtures are checked against HM's
reconstruction instead, since FFmpeg lacks bypass alignment and differs
on lossless rotation / RDPCM. Rejected with `DecodeError::Unsupported`
rather than decoded wrongly: separate colour planes, bit depth > 12, SCC.
Display-order output (`with_display_order`) and recovery from damaged
slices are in place. `with_threads(n)` runs frame threading with row-level reference progress (2.5-3.8x with 4 threads), plus wavefront rows for a picture with nothing to overlap with; no hand-written SIMD (MC, SAO and
the inverse transform are compiler-vectorised): about 1.5-1.6x slower
than single-threaded FFmpeg on 8-bit, 1.3-1.5x faster on 10-bit
(`BENCHMARK.md`).

## Build Commands

- **Build:** `cargo build`
- **Build release:** `cargo build --release`
- **Test all:** `cargo test --release`
- **Run single test:** `cargo test --release <test_name>`
- **Lint:** `cargo clippy --release --all-targets -- -D warnings` (what CI runs)
- **Format:** `cargo fmt`
- **Play a file:** `cargo run --release --example play -- input.h265 [--fps 30] [--loop] [--threads N]` (colour conversion and HDR tone mapping in `examples/play/color.rs`, unit-tested by `cargo test`)
- **Dump YUV:** `cargo run --release --example dump_frames -- input.h265 out.yuv`
- **Benchmark:** `cargo run --release --example bench_realworld`

## Architecture

### Public API

```rust
use rust_h265::{Decoder, Frame, DecodeError, parse_annex_b, parse_hvcc, parse_nal, NalUnitType, Pixel, PixelData};
```

- `Decoder::new()` → `decode_nal(&NalUnit) -> Result<Option<Frame>>` → `flush() -> Option<Frame>`
- `parse_annex_b(&[u8])` — split Annex B bytestream (start-code delimited, `.h265` files)
- `parse_hvcc(&[u8], length_size)` — split length-prefixed NALs (MP4/MKV container packets)
- `parse_nal(&[u8])` — parse a single raw NAL (no framing)
- `Frame` has `y: PixelData`, `u: PixelData`, `v: PixelData`, `width`, `height`, `bit_depth`, `pic_order_cnt`
- `PixelData::U8(Vec<u8>)` for 8-bit, `PixelData::U16(Vec<u16>)` for 10-bit
- `with_threads(n)`: frame threading + row-level reference progress (+ wavefront rows for a picture with nothing to overlap); output identical for every thread count. Slice-data errors may come from a later `decode_nal` or from `next_error()`. A picture ends at the next picture's first slice, AUD / EOS / EOB, or `flush()` (any thread count), so the last frame always comes from `flush()`.
- Frames emitted in **decode order** by default — callers sort by POC within each CVS. `Decoder::new().with_display_order()` runs the spec C.5.2 output process instead (`output.rs`): `decode_nal` returns `Ok(None)`, frames come from `next_output()` and, at the end, `flush()` until `None`. `dump_frames` uses display order (`--decode-order` for the old path)

### Module layout

| Module | Purpose |
|--------|---------|
| `lib.rs` | Public re-exports, module declarations, `#[allow(dead_code)]` on internals |
| `pixel.rs` | `Pixel` trait (`u8`/`u16`), `PixelData` enum, bit-depth helpers (`mc_shift`, `bipred_shift`, etc.) |
| `decoder.rs` | Top-level `Decoder`, `Frame`, `PictureStateEnum` (u8/u16 dispatch), slice decode orchestration |
| `cu_tree.rs` | `PictureState<P>`, quad-tree CU/PU/TU decode, all CABAC syntax parsing, `SliceParams` |
| `inter_pred.rs` | MC luma 7/8-tap, chroma 4-tap (generic `<P: Pixel>`, 4:2:0 and 4:4:4 geometry), bi-pred, weighted pred |
| `intra_pred.rs` | Planar, DC, 33 angular modes, reference sample filtering (generic `<P: Pixel>`) |
| `inverse_transform.rs` | 4×4 DST, 4/8/16/32 IDCT, DC fast path; 8-32 use zero-skipping matrix kernels bounded by `ResidualBlock::nz_cols/nz_rows` |
| `residual_coding.rs` | CABAC coefficient decode, dequantization (with `qp_bd_offset`), transform_skip |
| `deblock.rs` | 8×8-grid deblocking, beta/tc scaling by `1 << (bit_depth - 8)` |
| `sao.rs` | Band offset + edge offset, per-CTB SAO params, slice boundary handling |
| `parallel.rs` | Row-band splitting of the three planes and scoped-thread execution (`for_each_band`), used by the loop filters for `with_threads` |
| `shared.rs` | The only `unsafe` module: `SharedTable` (picture planes / tables, owned or per-worker views with element/range access only), `RowProgress` (per-row progress, failure, condvar waiting), `AccessCheck` (test builds) |
| `rowfilter.rs` | Frame threading: deblocking and SAO row by row as a picture's CTB rows finish, publishing final rows in `DecodedPicture::progress`; rejects slices writing published rows |
| `wavefront.rs` | WPP row-parallel slice decode (`decode_rows`), `decode_ctb` shared with the sequential loop, undo of rows below a failure |
| `output.rs` | Display-order output process (spec C.5.2 bumping, NoOutputOfPriorPicsFlag), used by `with_display_order` |
| `dpb.rs` | `DecodedPicture` (with `PixelData` planes), DPB, RPS, ref list construction |
| `cabac.rs` | CABAC arithmetic engine (renorm, bypass, terminate) |
| `cabac_tables.rs` | LPS range, state transition, context init values |
| `slice.rs` | Slice header parsing, `LongTermRefPicSet`, `PredWeightTable` |
| `sps.rs` / `pps.rs` / `vps.rs` | Parameter set parsing |
| `sei.rs` | SEI message parsing (`parse_sei`), `SeiMessage`, `HdrMetadata` |
| `nal.rs` | Annex B parsing, EPB removal, 2-byte NAL header |

### Key design patterns

- **`Pixel` trait generics:** All pixel-processing functions are `<P: Pixel>`. `PictureState<P>` stores `Vec<P>` planes. The decoder dispatches at runtime via `PictureStateEnum { U8(...), U16(...) }` with a `with_picture_state!` macro.
- **`SliceParams`** bundles per-slice state (ref lists, merge candidates, QP offsets, weight tables) passed to CU decode functions. Separate from `PictureState` which is per-picture mutable state.
- **Bit-depth parameterization:** `pixel::mc_shift(bit_depth)` = `14 - bit_depth`, `pixel::bipred_shift(bit_depth)` = `15 - bit_depth`. Dequant uses `qp + 6*(bit_depth-8)`. Deblock scales beta/tc by `1 << (bit_depth-8)`.
- **MC kernels are written for auto-vectorisation:** `inter_pred::filter_px` / `filter_v_i16` loop tap-major over fixed 8-lane chunks (`&[P; 8]` row windows, `[i16; 8]` / `[i32; 8]` accumulators) with a scalar tail for narrow chroma, which LLVM keeps in registers and turns into NEON/SSE. Do not reintroduce per-row accumulator arrays (`[0; MAX_PB_SIZE]` zero-filled per row), per-sample index closures or per-pixel bounds-checked writes: replacing the per-row arrays with chunks took 11-16% off total decode time. 8-bit first passes accumulate in i16 (bounded by `MAX_FILTER_ABS_SUM * 255`), deeper samples and the 2-D second pass in i32. Bi-prediction / weighted intermediates (`mc_luma_i16` / `mc_chroma_i16`, `McScratch`) are i16, as in HM and FFmpeg.
- **Picture buffer pool:** `decoder::PicturePool` keeps the last finished `PictureState` (its tables are refilled with their initial values by `PictureState::new_recycled`) and the planes / motion field of pictures that leave the DPB. Recycled sample planes are *not* cleared: decoding writes every sample inside the picture (a CTB that fails is reset to undecoded in `wavefront::decode_ctb` and grey-filled with the others) and nothing reads the CTU-alignment padding. Do not add code that relies on zero-initialised planes; refill any new table in `new_recycled`.
- **Boundary-strength tables start each picture at 0:** `compute_deblocking_boundary_strengths` skips the internal PU edges of single-PU CUs (`PictureState::cu_single_pu`) and leaves them 0, and `deblock_picture` skips all-zero runs. Keep the tables refilled with 0 in `new_recycled`, and only write an edge's strength from the block that owns it.
- **Inverse transform zero bounds:** `ResidualBlock::nz_cols` / `nz_rows` come from the coded coefficient groups, not `last_sig_x/y` (with horizontal / vertical scans earlier coefficients lie beyond the last one). The 8-32 point kernels (`impl_idct_skip!`) are even/odd matrix products, bit-identical to the butterflies (kept under `cfg(test)` as the reference for `skip_transforms_match_butterflies`).
- **Reused MC scratch buffers:** `inter_pred::McScratch` (owned by `PictureState`, lent to each PU by `motion_compensation_cu`) holds the bi-pred / weighted intermediates and the separable-filter temporary, sized for 64×64 luma and 64×64 chroma (4:4:4). Do not reintroduce per-call zero-initialised stack arrays in the MC path: zero-filling ~100 KB per bi-predicted block cost 7-10% of total decode time on 1080p content.

## Testing Strategy

- All tests byte-exact against FFmpeg
- Fixtures in `testdata/` (committed in-tree, < 1 MB each)
- Large outputs (1080p, 10-bit) use SHA-256 hashes
- `decode_and_hash()` helper handles both `PixelData::U8` and `PixelData::U16` (10-bit hashes as LE u16 bytes)
- `bench_realworld` downloads Big Buck Bunny and transcodes 6 fixtures (4 × 8-bit, 2 × 10-bit)
- HM reference encoder used for PCM fixture (x265/kvazaar don't emit PCM blocks)
- kvazaar used for `pps_loop_filter_across_slices_enabled_flag = 0` fixture
- `DecodeLimits` (`Decoder::with_limits`) caps per-picture pixels (Level 6.2 MaxLumaPs) and estimated memory; SPS exceeding it returns `DecodeError::ResourceLimit`
- 4:4:4 fixtures (x265 `--input-csp i444`): `intra444_96x96`, `intra444_10bit_96x96`, `intra444_100x68` (conformance window in luma units), `inter444_96x96` (P), `inter444_b_96x96` (B + weighted pred), `inter444_10bit_96x96`, `inter444_100x68`
- 4:2:2 fixtures: `intra422_x265_64x64`, `inter422_100x68`, `inter422_10bit_100x68`, `inter422_12bit_100x68`, `inter422_ctu16_slices_200x136`, `tiles422_hm_104x72`, `pcm422_hm_104x72`, `cip422_wpp_slices_hm_104x72`, `rext422_lossless_rdpcm_hm_104x72`, `rext422_qpadj_hm_104x72`. Check 4:2:2 against the encoder's reconstruction (x265 `-r`, HM `-o`): FFmpeg gets a few deblocked Cr samples wrong with 16x16 CTUs
- `vui_color_x265_64x64`: VUI colour description with three different codes
- SEI fixtures: `sei_hdr10_x265_104x72` (HDR10, B-frames, two IDRs), `sei_hm_104x72` (time code, orientation, ambient, recovery point), both with checksum picture hashes (x265 `--hash 2`, CRC, writes wrong values). HM writes a negative time code offset as sign and magnitude; the spec (and we) read two's complement
- 4:0:0 fixtures: `mono_x265_100x68`, `mono_10bit_x265_100x68`, `mono_12bit_x265_100x68` (B + weighted pred), `mono_pcm_hm_104x72`, `mono_lossless_hm_104x72`, `mono_wpp_slices_hm_104x72`, `mono_tiles_kvazaar_384x256`
- Tiles with real content: `tiles_inter_kvazaar_384x256.h265` (kvazaar 3x2, IPPP, no filtering across tiles), `tiles_hm_no_lf_across_832x256.h265` / `tiles_hm_lf_across_832x256.h265` (HM, non-uniform 3x2, both loop-filter-across-tiles settings), `tiles_resize.h265` (resolution change keeping the PPS)
- `inter420_100x68.h265`: non-CTB-aligned width with inter prediction (reference plane stride != width)
- `pcm444_hm_64x64.h265` / `pcm444_10bit_hm_64x64.h265`: HM-encoded 4:4:4 PCM (full-size chroma payload), 8-bit and 10-bit
- Building HM on macOS with AppleClang 17 / Homebrew OpenSSL 3: drop `-Werror` from `cmake/CMakeBuild/cmake/modules/BBuildEnv.cmake` and stub the `EVP_PKEY_size` call in `SEIDigitallySignedContent.cpp`
- `open_gop_cra.h265` / `seek_to_cra.h265`: x265 `--open-gop` with a mid-stream CRA (POC 150, past the LSB half-range) and the same stream cut to start at the CRA

## Important Pitfalls

- **10-bit MC shifts:** Sub-pel filter output needs `>> (bit_depth - 8)` before the final `>> mc_shift` in both direct-output (`mc_luma`/`mc_chroma`) and intermediate (`mc_luma_i32`/`mc_chroma_i32`) paths. Missing this produces values ~4× too large on 10-bit.
- **`qp_bd_offset`:** Dequant QP must include `6 * (bit_depth - 8)`. For 10-bit this is 12. Without it, dequantized coefficients are wildly wrong.
- **SAO merge flags at slice boundaries:** `sao_merge_left_flag` / `sao_merge_up_flag` must NOT be decoded when the neighbor CTB is in a different slice. Missing this desyncs CABAC for the rest of that slice.
- **`split_cu_flag` neighbor availability:** Must check `tab_slice_addr_rs` for cross-slice neighbors (not just picture boundaries). Missing this causes wrong CABAC context in multi-slice pictures.
- **Inter 4×4 luma TU:** The 4×4 DST is only for intra; inter 4×4 uses regular DCT. Also, `do_chroma_deferred` (blk_idx == 3) must be handled for both intra AND inter paths.
- **prevTid0Pic and CRA:** Per spec 8.3.1 an IRAP is an ordinary prevTid0Pic candidate: store its real POC, never reset to 0 (only an IDR has POC 0). A CRA that starts decoding (first picture or after EOS) has NoRaslOutputFlag = 1: force POC MSB = 0 and skip its RASL pictures, as FFmpeg does.
- **Chroma geometry is not hard-coded 4:2:0:** `PictureState::chroma_shift_w/h` (log2 SubWidthC/SubHeightC) and `Sps::chroma_array_type()` drive every luma-to-chroma mapping. Conformance-window offsets are in chroma units, so they scale by SubWidthC (2 for 4:2:0, 1 for 4:4:4). 4:4:4 chroma: TBs match luma size (no 4×4 deferral), cbf signalled at every size, per-PU chroma modes for NxN, luma-style reference smoothing, chroma QP = Min(qPi, 51), deblock on the 8-sample grid. Inter chroma MC uses `chroma_mv()` = `mv * 2 >> log2(SubWidthC)` in eighth-chroma-sample units, chroma block = PU size >> shift, and the chroma MC scratch buffers are sized 64×64.
- **4:2:2 has two chroma blocks per transform unit:** square, one above the other, half the luma TB's width, each with its own cbf (`TransformTreeCbf::cbf_cb[1]` / `cbf_cr[1]`). The lower one is intra predicted after the upper one is reconstructed (`decode_chroma_residuals`), so it cannot be predicted up front with it. In luma samples a chroma block is twice as wide as high: `compute_avail` takes both dimensions. Chroma intra modes go through the `MODE_422` map, and scan order and implicit RDPCM use the mapped mode.
- **Lossless + implicit RDPCM turns off only the angular edge filters**, not the DC filter (HM; spec 8.4.4.2.5 / 8.4.4.2.6).
- **SEI belongs to a picture, on the calling thread:** prefix SEI waits in `Decoder::pending_sei` for the next first slice, suffix SEI goes to `current_picture`; both reach the `Frame` in `finish_picture` / `collect_picture`, never through the picture's thread. `Decoder::hdr` is reset at a picture with NoRaslOutputFlag = 1 (a new coded video sequence, as FFmpeg does), not at every IRAP. SEI must never make `decode_nal` fail. The picture hash covers the uncropped picture, each plane at its own bit depth.
- **Monochrome has empty chroma planes:** with `chroma_array_type == 0`, `u_plane` / `v_plane` have length 0 and `uv_stride` is 0 (shifts are 0), so code cutting all three planes into rows works unchanged, but anything addressing a chroma block must check `chroma_array_type` first. Not coded: `slice_sao_chroma_flag`, the chroma weights, `intra_chroma_pred_mode`, chroma cbf, PCM chroma. The SPS parser sets the unused chroma bit depths to luma's.
- **Reference planes keep the CTU-aligned stride:** `DecodedPicture::y_stride` / `uv_stride` come from `PictureState`, not from `width`. Motion compensation must read references through those fields; using `width` as the stride silently corrupts every inter picture when the width is not a multiple of the CTB size (e.g. 100×68 with CTU 32).
- **Neighbour availability (spec 6.4.1) means same slice AND same tile:** use `cu_tree::neighbour_available` for CABAC context neighbours (split_cu_flag, cu_skip_flag), MPM candidates and similar; SAO merge and merge/AMVP candidates do their own slice+tile checks. Loop filters must honour `loop_filter_across_tiles_enabled_flag` (`PictureState::filter_across_tiles`). Flat-content fixtures hide these bugs; test tiles with real content (`tiles_inter_kvazaar_384x256.h265`, `tiles_hm_*_832x256.h265`).
- **QP prediction uses the CU origin:** `cu_qp_delta` coded in a TU derives qPY_PRED from the CU origin (`PictureState::cu_origin`), not the TU or transform-tree base. In a CU larger than the quantization group the two differ and the TU version reads stale QPs from inside the CU. Only 64×64 CTBs with `diff_cu_qp_delta_depth > 0` expose it.
- **Luma and chroma bit depths can differ:** use `PictureState::bit_depth_c` / `sps.bit_depth_chroma` for every chroma path (MC shifts, weighted prediction, intra default value, clipping, SAO offset cMax). `Sps::needs_u16_samples()` picks the sample type from both depths.
- **Unsupported features are rejected, not ignored:** the SPS parser reads the VUI (`parse_vui`, keeping only the colour description, `Sps::color`) and skips the HRD to reach the extensions; SCC returns `Unsupported`. A failed SPS/PPS is stored in the ID table as its error (activation returns it), so it replaces an older set with the same ID.
- **Range extensions:** flags live in `Sps::range` and the PPS range fields. The PPS range fields apply only with a range-extensions SPS profile (`general_profile_idc >= 4`, inferred from the compatibility flags when 0, as FFmpeg): `Pps::resolve_tile_geometry` resets them otherwise and reports a deferred `range_extension_error` only for RExt. Rotation applies to transform-skip *and* transquant-bypass 4×4 intra blocks (HM; FFmpeg skips bypass). StatCoeff (persistent Rice) lives in `CabacContexts`, so it resets and syncs with the contexts. Extended precision with a coefficient range above 16 bits uses `ResidualBlock::coeffs_wide` and `inverse_transform::inverse_transform_ext`; the 8-bit path is unchanged. With WPP and tiles together, a CTB row of a tile is a substream (`tile_col_start` in `decode_slice`). Verify RExt work with the JCT-VC-RExt suite and the HM-recon fixtures (`test_decode_rext_tools_match_hm`); FFmpeg lacks extended precision and bypass alignment and differs on lossless RDPCM.
- **Conformance:** `tools/conformance/run_suite.py` runs the JCT-VC suites from Fluster's JSON (see its README). Re-run it after changes to parsing, prediction or loop filters.
- **Threaded loop filters must stay band-local:** `deblock_picture` runs vertical edges on bands `[y0, y1)` (multiples of 16 luma rows), then horizontal edges on bands `[y0 - 4, y1 - 4)` (an edge at row y touches rows y-4..=y+3; chroma edges y-2..=y+1); SAO runs per band of CTB rows reading the shared snapshot. A change that makes a filter read or write further from its edge breaks this; `threaded_decode_matches_single_thread` and the conformance suites with `dump_frames --threads 7` catch it. `Decoder` must stay `Send` (compile-time assertion in `decoder.rs`): no `Rc` / `RefCell` in pictures or picture state.
- **Picture end and stray slices:** a picture ends at the next picture's first slice, AUD / EOS / EOB, or `flush` (never on its last CTB: a picture thread cannot report that in time), and `PictureState::decoded_rows` (`rowfilter::DecodedRows`) rejects a slice rewriting a complete CTB row, in every mode (the sequential loop checks before each CTB; the wavefront path stops at `DecodedRows::first_frozen`, the same CTB computed up front). Thread-count equivalence covers damaged streams: `fuzz/fuzz_targets/decode_threaded.rs` compares frames and sorted errors of 1 vs 3 threads, and its crashes are in `testdata/fuzz_threaded_*.h265`.
- **Slice segments must chain (FFmpeg's checks):** a dependent segment needs the previous segment to have got through its header and reference lists (`Decoder::slice_initialized`, on the calling thread) and the CTB before it to carry its slice address (checked in `PictureDecode::decode_slice`, on the picture's thread, so every thread count sees the same table); it cannot start the picture; every slice of a picture has the first slice's NAL unit type. Without them a lost or failed segment lets the next one decode silently with the wrong CABAC state or header.
- **Wavefront protocol (`shared.rs`):** while decoding CTB `(r, c)` a worker writes only that CTB and reads its own row, finished CTBs of rows above (it waits for `(r-1, c+1)`), or CTBs `c-1` and later of row `r+1` (not started yet; A0 merge availability reads them). Decode-path code must use element / range indexing on `PictureState` tables, never whole-table access (`Deref` panics on a view), and every range must lie within one table row: a range from a block's first to its last sample also covers the start of its last row, which can be the CTB row's bottom sample row that the row below is reading (Miri found exactly this race). Write blocks through `cu_tree::with_block`, which a wavefront worker (`row_exact`) runs through a scratch copy written back row by row. Miri checks it: `cargo +nightly miri test --lib -- shared:: parallel::` and `MIRIFLAGS=-Zmiri-disable-isolation cargo +nightly miri test --lib threaded_decode_small` (CI runs both). In test builds `AccessCheck` asserts every access: `threaded_decode_matches_single_thread`, `threaded_wpp_damage_matches_single_thread` and the ignored `wavefront_matches_on_directory` (point `RUST_H265_WPP_DIR` at the conformance vectors) exercise it.
- **Frame threading (`decoder.rs` picture threads, `rowfilter.rs`):** the calling thread does everything that must follow stream order (parameter sets, slice headers, POC, RPS, reference lists, output process) and sends each picture's thread `SliceJob`s; picture tasks run on `Decoder::workers` (`parallel::ThreadPool`, `threads + 1` workers, FIFO so a picture never waits on a queued older one); the picture enters the DPB at its first slice, owning its planes / motion field / slice map, with the state holding views (`lend_shared`), so any DPB lookup made while it decodes must skip it as `resolve_ref_pics` does (a damaged RPS naming the current POC otherwise makes the picture wait on its own rows forever). Row filter schedule: deblock row `r` only after row `r + 1` is decoded (intra prediction of row `r + 1` reads unfiltered row `r`), SAO row `r` after row `r + 1` is deblocked, then rows `< y1(r)` are final and published. Readers: MC waits for `ref_rows` (block bottom + MV + 8 luma rows) and reads a slice ending there (`ref_plane`; in tests `ref_sample` asserts it never reads past it), temporal MVP waits for the collocated CTB row. Never read a DPB picture's planes as a whole slice; never write a published row. MC must clamp to the reference's dimensions, not the current picture's. The DPB is cleared when the picture format or geometry (size, CTB / min CB size) changes, so references always share the current geometry (a debug assertion in `decode_slice` checks it); temporal MVP still skips positions outside the collocated picture.
- **Adding a `PictureState` field:** classify it in `worker_view` / `take_worker_state` (cu_tree.rs): a per-picture table (a `SharedTable`, viewed by workers; add its geometry in `attach_checks` and initial value in `reset_ctbs`, matching `new_recycled`), per-thread decoding state (copied back from the worker that decoded the slice's last CTB), a picture-level flag set while decoding (merged, like `any_no_filter`), or scratch. Decoding state that carries across CTB rows in sequential order breaks wavefront decoding: exclude the feature in `wavefront::applies` (as for chroma QP offset lists).
- **EPB compensation for WPP entry points:** `entry_point_offset` is in NAL-byte space (includes EPBs). Must convert to RBSP-byte offset by subtracting EPB count.
