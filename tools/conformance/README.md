# Conformance testing

Runs the official JCT-VC HEVC conformance bitstreams against `rust_h265`
and compares the MD5 of the decoded output with the expected value.

The test vectors and expected MD5s come from the suite definitions of
[Fluster](https://github.com/fluendo/fluster) (`test_suites/h.265/*.json`),
which point at the ITU conformance bitstream archive. Only the JSON is used
as data; Fluster itself is not needed.

## Running

```sh
cargo build --release --example dump_frames
curl -LO https://raw.githubusercontent.com/fluendo/fluster/HEAD/test_suites/h.265/JCT-VC-HEVC_V1.json
python3 -I tools/conformance/run_suite.py JCT-VC-HEVC_V1.json \
    target/release/examples/dump_frames /path/to/workdir [--only NAME ...]
```

The runner downloads each vector's ZIP into `workdir/zips/` (checked against
the suite's checksum), extracts only the named bitstream, decodes it with
`dump_frames` (display order from the decoder's spec output process),
and compares the MD5 of the YUV output. Results go to
`workdir/results-<suite>.json`. Outputs of failing vectors are kept in
`workdir/out/` for analysis.

## Status

JCT-VC-HEVC_V1 (147 vectors, Main and Main 10): see the table below, which
is updated as failures are fixed.

| Date | Pass | Notes |
|---|---:|---|
| 2026-10-28 | 95 / 147 | First run. |
| 2026-10-28 | 100 / 147 | Slice header extension skipped; per-slice reference lists; RASL skipped after BLA; reserved VCL NAL types ignored; LSB-only long-term references resolved; long-term MV prediction rules. |
| 2026-10-28 | 121 / 147 | pic_output_flag; weighted bi-prediction and 10-bit offsets; 10-bit QP range; lossless/PCM loop-filter protection and PCM CU edges; per-slice deblocking offsets and disable; raster slice addresses with tiles; tile-start context/QP resets; spec slice-boundary rules for mixed across-slice flags. |
| 2026-10-28 | 143 / 147 | SPS/PPS stored by ID and activated per picture; per-sample constrained intra prediction; single merge candidate list at the CU origin; SAO diagonal-CTB availability; MV sum wraps modulo 2^16; cu_qp_delta predicted from the CU origin (also fixed WPP_A/D/E/F); deblocking compares references through each slice's own lists; different luma and chroma bit depths. |
| 2026-10-28 | 147 / 147 | Display-order output (`Decoder::with_display_order`, spec C.5.2 bumping and NoOutputOfPriorPicsFlag), used by `dump_frames`: BUMPING_A, NoOutPrior_A/B, RAP_B. |

JCT-VC-RExt (49 vectors, range extensions): the 36 vectors in
monochrome, 4:2:0 or 4:4:4 up to 12 bits are expected to pass. The other 13
are 4:2:2 or 16-bit and are rejected with `Unsupported`.

| Date | Pass | Notes |
|---|---:|---|
| 2026-10-28 | 3 / 34 (8-, 10-, 12-bit) | GENERAL_8b_420, GENERAL_10b_420 and GENERAL_12b_420 pass. The rest enable RExt tools and are rejected; FFmpeg passes 14 of the 8- and 10-bit ones. |
| 2026-10-28 | 26 / 34 | RExt coding tools except extended precision and CABAC bypass alignment; WPP with tiles; 4:4:4 32x32 chroma scaling lists. FFmpeg passes 21. |
| 2026-10-28 | 34 / 34 | Extended precision processing and CABAC bypass alignment (neither in FFmpeg). |
| 2026-12-21 | 36 / 36 | Monochrome: GENERAL_8b_400 and GENERAL_12b_400. |
