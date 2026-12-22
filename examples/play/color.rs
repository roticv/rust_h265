//! Decoded frames to displayable RGB: the stream's matrix, range and bit
//! depth, and for HDR (PQ, HLG) or wide-gamut video a conversion to SDR
//! BT.709.
//!
//! Assumes an SDR display and skips what a real player would refine:
//! chroma is upsampled by repetition and the gamut is clipped.

use rust_h265::{ColorInfo, Frame, HdrMetadata, PixelData};

/// Luminance of SDR white in HDR content, in cd/m² (ITU-R BT.2408).
const SDR_WHITE: f32 = 203.0;
/// Peak assumed for HLG, and for PQ without metadata, in cd/m².
const DEFAULT_PEAK: f32 = 1000.0;
/// Entries in the lookup tables.
const LUT: usize = 4096;

type Matrix = [[f32; 3]; 3];

/// What a conversion depends on besides the samples.
#[derive(Clone, Copy, PartialEq)]
pub struct Params {
    pub bit_depth: u8,
    pub chroma_format_idc: u32,
    pub color: ColorInfo,
    pub hdr: HdrMetadata,
    /// Picture height, to guess an unspecified matrix from.
    pub height: u32,
}

impl Params {
    pub fn of(f: &Frame) -> Self {
        Self {
            bit_depth: f.bit_depth,
            chroma_format_idc: f.chroma_format_idc,
            color: f.color,
            hdr: f.hdr,
            height: f.height,
        }
    }

    /// Transfer function code (H.273), 16 = PQ and 18 = HLG.
    fn transfer(&self) -> u8 {
        self.hdr.preferred_transfer.unwrap_or(self.color.transfer)
    }

    /// Matrix code (H.273). When unspecified: BT.709 for HD, BT.601 below,
    /// as players do.
    fn matrix(&self) -> u8 {
        match self.color.matrix {
            2 if self.height > 576 => 1,
            2 => 6,
            m => m,
        }
    }

    /// One line for the user.
    pub fn describe(&self) -> String {
        let matrix = match self.matrix() {
            0 => "RGB",
            1 => "BT.709",
            5 | 6 => "BT.601",
            8 => "YCgCo",
            9 | 10 => "BT.2020",
            _ => "other",
        };
        let guess = if self.color.matrix == 2 {
            " (guessed)"
        } else {
            ""
        };
        let range = if self.color.full_range {
            "full"
        } else {
            "limited"
        };
        let hdr = match self.transfer() {
            16 => ", PQ tone-mapped to SDR",
            18 => ", HLG tone-mapped to SDR",
            _ => "",
        };
        format!(
            "{}-bit, {matrix} matrix{guess}, {range} range{hdr}",
            self.bit_depth
        )
    }
}

/// Converts frames with the same `Params`.
pub struct Converter {
    pub params: Params,
    /// Normalised (Y, Cb, Cr) to R'G'B'.
    to_rgb: Matrix,
    /// Offset and scale normalising a luma / chroma sample.
    luma: (f32, f32),
    chroma: (f32, f32),
    /// For video that is not SDR BT.709 already.
    light: Option<LightConversion>,
}

/// The conversion done on linear light.
struct LightConversion {
    /// R'G'B' code value (0..=1) to linear light: 1.0 is SDR white, except
    /// for HLG, where it is scene light and 1.0 the peak.
    linear: Vec<f32>,
    /// HLG: factor from scene light to display light, by scene luminance.
    hlg_ootf: Option<Vec<f32>>,
    /// Luminance weights of the source primaries, for the above.
    luminance: [f32; 3],
    /// Source to BT.709 primaries.
    gamut: Matrix,
    /// HDR: factor compressing a colour, by its largest component.
    tone_map: Option<Vec<f32>>,
    /// Linear light to display code value.
    encode: Vec<u8>,
}

impl Converter {
    pub fn new(params: Params) -> Self {
        let max = ((1u32 << params.bit_depth) - 1) as f32;
        let unit = (1u32 << (params.bit_depth - 8)) as f32;
        let (luma, mut chroma) = if params.color.full_range {
            ((0.0, 1.0 / max), (128.0 * unit, 1.0 / max))
        } else {
            (
                (16.0 * unit, 1.0 / (219.0 * unit)),
                (128.0 * unit, 1.0 / (224.0 * unit)),
            )
        };
        let to_rgb = match params.matrix() {
            // Planes are G, B, R, all coded like luma.
            0 => {
                chroma = luma;
                [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            }
            // YCgCo
            8 => [[1.0, -1.0, 1.0], [1.0, 1.0, 0.0], [1.0, -1.0, -1.0]],
            4 => matrix_from(0.30, 0.11),
            5 | 6 => matrix_from(0.299, 0.114),
            7 => matrix_from(0.212, 0.087),
            9 | 10 => matrix_from(0.2627, 0.0593),
            _ => matrix_from(0.2126, 0.0722),
        };
        Self {
            params,
            to_rgb,
            luma,
            chroma,
            light: LightConversion::new(&params),
        }
    }

    /// One pixel, as 0x00RRGGBB.
    fn pixel(&self, y: u16, u: u16, v: u16) -> u32 {
        let y = (f32::from(y) - self.luma.0) * self.luma.1;
        let u = (f32::from(u) - self.chroma.0) * self.chroma.1;
        let v = (f32::from(v) - self.chroma.0) * self.chroma.1;
        let rgb = multiply(&self.to_rgb, [y, u, v]);
        let [r, g, b] = match &self.light {
            Some(light) => light.convert(rgb),
            None => rgb.map(to_u8),
        };
        u32::from(r) << 16 | u32::from(g) << 8 | u32::from(b)
    }

    /// The frame as 0x00RRGGBB pixels, converted on `threads` threads.
    pub fn convert(&self, f: &Frame, threads: usize) -> Vec<u32> {
        let (width, height) = (f.width as usize, f.height as usize);
        let mut out = vec![0u32; width * height];
        let rows_per_band = height.div_ceil(threads.max(1)).max(1);
        std::thread::scope(|s| {
            for (band, rows) in out.chunks_mut(width * rows_per_band).enumerate() {
                let first_row = band * rows_per_band;
                s.spawn(move || match (&f.y, &f.u, &f.v) {
                    (PixelData::U8(y), PixelData::U8(u), PixelData::U8(v)) => {
                        self.convert_rows([y, u, v], width, first_row, rows)
                    }
                    (PixelData::U16(y), PixelData::U16(u), PixelData::U16(v)) => {
                        self.convert_rows([y, u, v], width, first_row, rows)
                    }
                    _ => unreachable!("planes of one frame have one sample type"),
                });
            }
        });
        out
    }

    fn convert_rows<P: Copy + Into<u16>>(
        &self,
        [y, u, v]: [&[P]; 3],
        width: usize,
        first_row: usize,
        out: &mut [u32],
    ) {
        // Chroma subsampling shifts: horizontal (4:2:0, 4:2:2), vertical
        // (4:2:0).
        let sw = u32::from(matches!(self.params.chroma_format_idc, 1 | 2));
        let sh = u32::from(self.params.chroma_format_idc == 1);
        let neutral = 1u16 << (self.params.bit_depth - 1);
        for (i, out) in out.chunks_mut(width).enumerate() {
            let row = first_row + i;
            let y = &y[row * width..][..width];
            if self.params.chroma_format_idc == 0 {
                for (out, &y) in out.iter_mut().zip(y) {
                    *out = self.pixel(y.into(), neutral, neutral);
                }
                continue;
            }
            let chroma_width = width >> sw;
            let chroma = (row >> sh) * chroma_width;
            let (u, v) = (&u[chroma..][..chroma_width], &v[chroma..][..chroma_width]);
            for (col, (out, &y)) in out.iter_mut().zip(y).enumerate() {
                *out = self.pixel(y.into(), u[col >> sw].into(), v[col >> sw].into());
            }
        }
    }
}

impl LightConversion {
    /// `None` when the video can be shown as it is.
    fn new(params: &Params) -> Option<Self> {
        let transfer = params.transfer();
        let is_hdr = matches!(transfer, 16 | 18);
        // Luminance weights (the Y row of RGB to XYZ) and matrix to BT.709.
        let (luminance, gamut) = match params.color.primaries {
            9 => (
                [0.2627, 0.6780, 0.0593],
                [
                    [1.6605, -0.5876, -0.0728],
                    [-0.1246, 1.1329, -0.0083],
                    [-0.0182, -0.1006, 1.1187],
                ],
            ),
            // Display P3
            12 => (
                [0.2290, 0.6917, 0.0793],
                [
                    [1.2249, -0.2249, 0.0],
                    [-0.0421, 1.0421, 0.0],
                    [-0.0196, -0.0786, 1.0983],
                ],
            ),
            _ if is_hdr => (
                [0.2126, 0.7152, 0.0722],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            ),
            _ => return None,
        };
        let table = |f: &dyn Fn(f32) -> f32| -> Vec<f32> {
            (0..LUT).map(|i| f(i as f32 / (LUT - 1) as f32)).collect()
        };
        let peak = match transfer {
            16 => pq_peak(&params.hdr),
            _ => DEFAULT_PEAK,
        };
        Some(Self {
            linear: match transfer {
                16 => table(&|e| pq_to_nits(e) / SDR_WHITE),
                18 => table(&hlg_to_scene),
                _ => table(&|e| e.powf(2.2)),
            },
            // BT.2100 HLG OOTF: system gamma 1.2 at a 1000 cd/m² peak.
            hlg_ootf: (transfer == 18)
                .then(|| table(&|i| (i * i).powf(0.2) * DEFAULT_PEAK / SDR_WHITE)),
            luminance,
            gamut,
            // Indexed by the square root of light over PQ's maximum.
            tone_map: is_hdr.then(|| {
                table(&|i| {
                    let nits = (i * i * 10_000.0).max(1e-3);
                    tone_map(nits, peak) / nits
                })
            }),
            encode: (0..LUT)
                .map(|i| {
                    let light = (i as f32 / (LUT - 1) as f32).powi(2);
                    to_u8(light.powf(1.0 / 2.2))
                })
                .collect(),
        })
    }

    fn convert(&self, rgb: [f32; 3]) -> [u8; 3] {
        let mut light = rgb.map(|c| lookup(&self.linear, c));
        if let Some(ootf) = &self.hlg_ootf {
            let [r, g, b] = self.luminance;
            let scene = r * light[0] + g * light[1] + b * light[2];
            let gain = lookup(ootf, scene.sqrt());
            light = light.map(|c| c * gain);
        }
        let mut light = multiply(&self.gamut, light).map(|c| c.max(0.0));
        if let Some(tone_map) = &self.tone_map {
            // By the largest component, which keeps the hue.
            let max = light[0].max(light[1]).max(light[2]);
            let gain = lookup(tone_map, (max * SDR_WHITE / 10_000.0).sqrt());
            light = light.map(|c| c * gain);
        }
        light.map(|c| lookup(&self.encode, c.sqrt()))
    }
}

/// The entry for `x` in 0..=1 (clamped).
fn lookup<T: Copy>(table: &[T], x: f32) -> T {
    // The cast saturates, so negative values and NaN give 0.
    let i = (x * (table.len() - 1) as f32 + 0.5) as usize;
    table[i.min(table.len() - 1)]
}

fn to_u8(x: f32) -> u8 {
    (x * 255.0 + 0.5) as u8 // saturates
}

fn multiply(m: &Matrix, [a, b, c]: [f32; 3]) -> [f32; 3] {
    m.map(|row| row[0] * a + row[1] * b + row[2] * c)
}

/// Y'CbCr to R'G'B' for luma weights `kr` and `kb` (H.273 matrix_coeffs).
fn matrix_from(kr: f32, kb: f32) -> Matrix {
    let kg = 1.0 - kr - kb;
    let (r_cr, b_cb) = (2.0 * (1.0 - kr), 2.0 * (1.0 - kb));
    [
        [1.0, 0.0, r_cr],
        [1.0, -b_cb * kb / kg, -r_cr * kr / kg],
        [1.0, b_cb, 0.0],
    ]
}

/// The content's peak luminance in cd/m²: MaxCLL, else the mastering
/// display's maximum.
fn pq_peak(hdr: &HdrMetadata) -> f32 {
    let max_cll = hdr
        .content_light_level
        .map(|c| f32::from(c.max_content_light_level));
    let mastering = hdr
        .mastering_display
        .map(|m| m.max_luminance as f32 / 10_000.0);
    [max_cll, mastering]
        .into_iter()
        .flatten()
        .find(|&nits| nits > 0.0)
        .unwrap_or(DEFAULT_PEAK)
        .clamp(SDR_WHITE, 10_000.0)
}

const PQ_M1: f32 = 2610.0 / 16384.0;
const PQ_M2: f32 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f32 = 3424.0 / 4096.0;
const PQ_C2: f32 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f32 = 2392.0 / 4096.0 * 32.0;

/// PQ EOTF (SMPTE ST 2084): code value to cd/m².
fn pq_to_nits(e: f32) -> f32 {
    let p = e.powf(1.0 / PQ_M2);
    10_000.0 * ((p - PQ_C1).max(0.0) / (PQ_C2 - PQ_C3 * p)).powf(1.0 / PQ_M1)
}

/// Inverse of `pq_to_nits`.
fn nits_to_pq(nits: f32) -> f32 {
    let p = (nits / 10_000.0).powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * p) / (1.0 + PQ_C3 * p)).powf(PQ_M2)
}

/// HLG inverse OETF (BT.2100): code value to scene light, both 0..=1.
fn hlg_to_scene(e: f32) -> f32 {
    const A: f32 = 0.178_832_77;
    const B: f32 = 1.0 - 4.0 * A;
    const C: f32 = 0.559_910_7;
    if e <= 0.5 {
        e * e / 3.0
    } else {
        (((e - C) / A).exp() + B) / 12.0
    }
}

/// Compress luminance from a `peak` display to SDR white (the BT.2390 EETF,
/// without black level lift): unchanged up to a knee, then rolling off to
/// reach SDR white at the peak.
fn tone_map(nits: f32, peak: f32) -> f32 {
    let source_max = nits_to_pq(peak);
    let target_max = nits_to_pq(SDR_WHITE) / source_max;
    let e = (nits_to_pq(nits) / source_max).min(1.0);
    let knee = 1.5 * target_max - 0.5;
    if e <= knee || knee >= 1.0 {
        return nits.min(SDR_WHITE);
    }
    // Hermite spline from (knee, knee), slope 1, to (1, target_max), slope 0.
    let t = (e - knee) / (1.0 - knee);
    let (t2, t3) = (t * t, t * t * t);
    let compressed = (2.0 * t3 - 3.0 * t2 + 1.0) * knee
        + (t3 - 2.0 * t2 + t) * (1.0 - knee)
        + (3.0 * t2 - 2.0 * t3) * target_max;
    pq_to_nits(compressed * source_max)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(bit_depth: u8, primaries: u8, transfer: u8, matrix: u8) -> Params {
        let mut color = ColorInfo::default();
        color.primaries = primaries;
        color.transfer = transfer;
        color.matrix = matrix;
        Params {
            bit_depth,
            chroma_format_idc: 1,
            color,
            hdr: HdrMetadata::default(),
            height: 1080,
        }
    }

    fn assert_close(a: f32, b: f32, tolerance: f32) {
        assert!((a - b).abs() <= tolerance, "{a} is not close to {b}");
    }

    #[test]
    fn limited_and_full_range() {
        for depth in [8, 10, 12] {
            let unit = 1 << (depth - 8);
            let mut p = params(depth, 1, 1, 1);
            let c = Converter::new(p);
            assert_eq!(c.pixel(16 * unit, 128 * unit, 128 * unit), 0);
            assert_eq!(c.pixel(235 * unit, 128 * unit, 128 * unit), 0xFF_FF_FF);
            // Below black and above white clip.
            assert_eq!(c.pixel(0, 128 * unit, 128 * unit), 0);
            assert_eq!(c.pixel(255 * unit, 128 * unit, 128 * unit), 0xFF_FF_FF);
            p.color.full_range = true;
            let c = Converter::new(p);
            assert_eq!(c.pixel(0, 128 * unit, 128 * unit), 0);
            assert_eq!(c.pixel(256 * unit - 1, 128 * unit, 128 * unit), 0xFF_FF_FF);
            assert_ne!(c.pixel(16 * unit, 128 * unit, 128 * unit), 0);
        }
    }

    /// 8-bit limited-range codes of pure red, green and blue.
    #[test]
    fn primaries_of_each_matrix() {
        for (matrix, codes) in [
            (1, [(63, 102, 240), (173, 42, 26), (32, 240, 118)]),
            (6, [(81, 90, 240), (145, 54, 34), (41, 240, 110)]),
            (9, [(74, 97, 240), (164, 47, 25), (29, 240, 119)]),
        ] {
            let c = Converter::new(params(8, 1, 1, matrix));
            for ((y, u, v), expected) in codes.into_iter().zip([0xFF_00_00, 0x00_FF_00, 0xFF]) {
                let got = c.pixel(y, u, v);
                for shift in [0, 8, 16] {
                    let (a, b) = (got >> shift & 0xFF, expected >> shift & 0xFF);
                    assert!(a.abs_diff(b) <= 2, "matrix {matrix}: {got:06x}");
                }
            }
        }
        // RGB: the planes are G, B, R.
        let mut p = params(8, 1, 1, 0);
        p.color.full_range = true;
        assert_eq!(Converter::new(p).pixel(1, 2, 3), 0x03_01_02);
    }

    #[test]
    fn unspecified_matrix_depends_on_size() {
        let mut p = params(8, 2, 2, 2);
        assert_eq!(p.matrix(), 1);
        p.height = 576;
        assert_eq!(p.matrix(), 6);
    }

    /// Reference levels from ITU-R BT.2408: SDR white, 203 cd/m², is 58% in
    /// PQ and 75% in HLG.
    #[test]
    fn transfer_functions() {
        assert_close(nits_to_pq(203.0), 0.58, 0.002);
        assert_close(pq_to_nits(1.0), 10_000.0, 1.0);
        assert_close(pq_to_nits(nits_to_pq(100.0)), 100.0, 0.1);
        assert_close(hlg_to_scene(1.0), 1.0, 1e-3);
        assert_close(hlg_to_scene(0.5), 1.0 / 12.0, 1e-6);
        assert_close(hlg_to_scene(0.75).powf(1.2) * 1000.0, 203.0, 1.0);
    }

    #[test]
    fn tone_map_curve() {
        for peak in [203.0, 400.0, 1000.0, 4000.0, 10_000.0] {
            assert_close(tone_map(peak, peak), SDR_WHITE, 0.5);
            assert_close(tone_map(5.0, peak), 5.0, 0.01);
            let curve: Vec<f32> = (0..200)
                .map(|i| tone_map(peak * i as f32 / 199.0, peak))
                .collect();
            assert!(curve.is_sorted(), "peak {peak}");
        }
    }

    /// Greys stay grey, black stays black and the peak becomes white.
    #[test]
    fn hdr_greys() {
        for transfer in [16, 18] {
            let mut p = params(10, 9, transfer, 9);
            let peak = if transfer == 16 {
                nits_to_pq(DEFAULT_PEAK)
            } else {
                1.0
            };
            // A preferred transfer function replaces the VUI's.
            p.hdr.preferred_transfer = Some(transfer);
            p.color.transfer = 14;
            let c = Converter::new(p);
            let grey = |e: f32| c.pixel((64.0 + e * 876.0).round() as u16, 512, 512);
            assert_eq!(grey(0.0), 0);
            for i in 0..=20 {
                let bytes = grey(peak * i as f32 / 20.0).to_be_bytes();
                assert!(bytes[1].abs_diff(bytes[2]) <= 1 && bytes[2].abs_diff(bytes[3]) <= 1);
            }
            assert!(grey(peak) & 0xFF >= 253, "{:06x}", grey(peak));
        }
    }

    #[test]
    fn peak_from_metadata() {
        use rust_h265::sei::{ContentLightLevel, MasteringDisplay};
        let mut hdr = HdrMetadata::default();
        assert_eq!(pq_peak(&hdr), DEFAULT_PEAK);
        hdr.mastering_display = Some(MasteringDisplay {
            primaries: [(0, 0); 3],
            white_point: (0, 0),
            max_luminance: 40_000_000,
            min_luminance: 50,
        });
        assert_eq!(pq_peak(&hdr), 4000.0);
        let mut light = ContentLightLevel {
            max_content_light_level: 0,
            max_pic_average_light_level: 0,
        };
        hdr.content_light_level = Some(light);
        assert_eq!(pq_peak(&hdr), 4000.0);
        light.max_content_light_level = 600;
        hdr.content_light_level = Some(light);
        assert_eq!(pq_peak(&hdr), 600.0);
    }
}
