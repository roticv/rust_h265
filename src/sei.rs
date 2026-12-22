//! Supplemental enhancement information (SEI): spec 7.3.5 and Annex D.
//!
//! [`parse_sei`] splits an SEI NAL unit into its messages and parses the
//! common ones; the decoder attaches them to the [`Frame`](crate::Frame)
//! they belong to (`Frame::sei`, and `Frame::hdr` for the metadata that
//! applies to a whole coded video sequence).

use crate::bitstream::BitstreamReader;

/// One SEI message.
///
/// A message the parser does not interpret, or whose payload is malformed,
/// is kept as [`Other`](Self::Other).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SeiMessage {
    /// Registered user data (ITU-T T.35), payload type 4: closed captions,
    /// HDR10+ dynamic metadata and others, by country and provider code.
    UserDataRegistered {
        /// `itu_t_t35_country_code` (0xB5 is the United States).
        country_code: u8,
        /// `itu_t_t35_country_code_extension_byte`, coded when
        /// `country_code` is 0xFF.
        country_code_extension: Option<u8>,
        /// The bytes after the country code, starting with the provider
        /// code.
        payload: Vec<u8>,
    },
    /// Unregistered user data, payload type 5, such as x265's settings
    /// string.
    UserDataUnregistered {
        /// `uuid_iso_iec_11578`, which identifies the kind of data.
        uuid: [u8; 16],
        /// The bytes after the UUID.
        payload: Vec<u8>,
    },
    /// Recovery point, payload type 6.
    RecoveryPoint(RecoveryPoint),
    /// Display orientation, payload type 47. `None` cancels an earlier one.
    DisplayOrientation(Option<DisplayOrientation>),
    /// Decoded picture hash, payload type 132.
    PictureHash(PictureHash),
    /// Time code, payload type 136: up to three clock timestamps, `None`
    /// for one that is not coded.
    TimeCode(Vec<Option<ClockTimestamp>>),
    /// Mastering display colour volume (SMPTE ST 2086), payload type 137.
    MasteringDisplay(MasteringDisplay),
    /// Content light level (MaxCLL / MaxFALL), payload type 144.
    ContentLightLevel(ContentLightLevel),
    /// Alternative transfer characteristics, payload type 147:
    /// `preferred_transfer_characteristics`, a VUI
    /// `transfer_characteristics` value (18 is HLG).
    AlternativeTransfer(u8),
    /// Ambient viewing environment, payload type 148.
    AmbientViewing(AmbientViewing),
    /// Any other message, or one whose payload is malformed.
    Other {
        /// `payloadType` (spec D.2.1).
        payload_type: u32,
        /// The payload, without emulation prevention bytes.
        payload: Vec<u8>,
    },
}

/// Colour volume of the display the content was mastered on (spec D.3.28).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MasteringDisplay {
    /// CIE 1931 (x, y) of the three primaries in units of 0.00002, in coded
    /// order: green, blue, red, as the spec suggests and encoders write.
    pub primaries: [(u16, u16); 3],
    /// CIE 1931 (x, y) of the white point in units of 0.00002.
    pub white_point: (u16, u16),
    /// Maximum luminance in units of 0.0001 cd/m².
    pub max_luminance: u32,
    /// Minimum luminance in units of 0.0001 cd/m².
    pub min_luminance: u32,
}

/// Light level bounds of the content (spec D.3.35). 0 means unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContentLightLevel {
    /// MaxCLL: the brightest pixel, in cd/m².
    pub max_content_light_level: u16,
    /// MaxFALL: the brightest picture average, in cd/m².
    pub max_pic_average_light_level: u16,
}

/// Viewing environment the content was made for (spec D.3.39).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmbientViewing {
    /// Illuminance in units of 0.0001 lux.
    pub illuminance: u32,
    /// CIE 1931 (x, y) of the ambient light in units of 0.00002.
    pub light: (u16, u16),
}

/// HDR metadata in effect for a picture.
///
/// These messages apply from the picture they come with to the end of the
/// coded video sequence, so encoders send them only at its start. The
/// decoder carries them over to the sequence's other pictures, in decoding
/// order.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct HdrMetadata {
    /// Mastering display colour volume.
    pub mastering_display: Option<MasteringDisplay>,
    /// MaxCLL / MaxFALL.
    pub content_light_level: Option<ContentLightLevel>,
    /// Ambient viewing environment.
    pub ambient_viewing: Option<AmbientViewing>,
    /// `preferred_transfer_characteristics`: the transfer function to use
    /// instead of the VUI's (18 is HLG).
    pub preferred_transfer: Option<u8>,
}

impl HdrMetadata {
    /// Take over the metadata `message` carries, if it carries any.
    pub(crate) fn apply(&mut self, message: &SeiMessage) {
        match message {
            SeiMessage::MasteringDisplay(m) => self.mastering_display = Some(*m),
            SeiMessage::ContentLightLevel(c) => self.content_light_level = Some(*c),
            SeiMessage::AmbientViewing(a) => self.ambient_viewing = Some(*a),
            SeiMessage::AlternativeTransfer(t) => self.preferred_transfer = Some(*t),
            _ => {}
        }
    }
}

/// A point from which pictures are correct when decoding starts here (spec
/// D.3.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecoveryPoint {
    /// POC distance from this picture to the recovery point.
    pub recovery_poc_cnt: i32,
    /// The pictures from the recovery point on match exactly.
    pub exact_match: bool,
    /// The pictures up to the recovery point may be visibly wrong because
    /// of a splice here.
    pub broken_link: bool,
}

/// How to transform the cropped picture for display (spec D.3.17): flip,
/// then rotate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DisplayOrientation {
    /// Flip horizontally.
    pub hor_flip: bool,
    /// Flip vertically.
    pub ver_flip: bool,
    /// Anticlockwise rotation in units of 360 / 65536 degrees.
    pub anticlockwise_rotation: u16,
    /// Applies to the following pictures in output order too, until the
    /// next such message or coded video sequence. The decoder does not
    /// carry it over.
    pub persistence: bool,
}

/// Hash of the decoded picture (spec D.3.19), over the whole picture before
/// cropping. One entry per colour component: one for monochrome, otherwise
/// three. The decoder does not check it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PictureHash {
    /// `picture_md5`
    Md5(Vec<[u8; 16]>),
    /// `picture_crc`
    Crc(Vec<u16>),
    /// `picture_checksum`
    Checksum(Vec<u32>),
}

/// One clock timestamp of a time code (spec D.3.27).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockTimestamp {
    /// `units_field_based_flag`
    pub units_field_based: bool,
    /// `counting_type`: how `n_frames` drops values.
    pub counting_type: u8,
    /// `discontinuity_flag`
    pub discontinuity: bool,
    /// `cnt_dropped_flag`: `n_frames` skipped a value (drop-frame).
    pub cnt_dropped: bool,
    /// Frame number within the second.
    pub n_frames: u16,
    /// Seconds; `None` when not coded (as the previous timestamp's).
    pub seconds: Option<u8>,
    /// Minutes; `None` when not coded.
    pub minutes: Option<u8>,
    /// Hours; `None` when not coded.
    pub hours: Option<u8>,
    /// `time_offset_value`, in clock ticks.
    pub time_offset: i32,
}

/// Parse the messages of an SEI NAL unit (`PrefixSei` or `SuffixSei`) from
/// its [`rbsp`](crate::NalUnit::rbsp).
///
/// Never fails: a message that runs past the end of the NAL unit is dropped
/// and malformed payloads come out as [`SeiMessage::Other`].
///
/// ```
/// use rust_h265::{SeiMessage, parse_sei};
///
/// // Content light level: type 144, 4 bytes, MaxCLL 1000, MaxFALL 400.
/// let rbsp = [144, 4, 0x03, 0xE8, 0x01, 0x90, 0x80];
/// let messages = parse_sei(&rbsp);
/// assert!(matches!(
///     messages[0],
///     SeiMessage::ContentLightLevel(c) if c.max_content_light_level == 1000
/// ));
/// ```
pub fn parse_sei(rbsp: &[u8]) -> Vec<SeiMessage> {
    // Messages are byte-aligned, so rbsp_trailing_bits is a 0x80 byte.
    let end = rbsp.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
    let mut data = match rbsp[..end].split_last() {
        Some((0x80, messages)) => messages,
        // No trailing bits: damaged. The zeros may be payload.
        _ => rbsp,
    };
    let mut messages = Vec::new();
    while !data.is_empty() {
        let Some(payload_type) = read_ff_coded(&mut data) else {
            break;
        };
        let Some(size) = read_ff_coded(&mut data) else {
            break;
        };
        let Some((payload, rest)) = data.split_at_checked(size as usize) else {
            break;
        };
        data = rest;
        messages.push(
            parse_payload(payload_type, payload).unwrap_or_else(|| SeiMessage::Other {
                payload_type,
                payload: payload.to_vec(),
            }),
        );
    }
    messages
}

/// `payloadType` / `payloadSize`: 0xFF bytes add 255 each, up to the first
/// other byte, which is added too.
fn read_ff_coded(data: &mut &[u8]) -> Option<u32> {
    let mut value = 0u32;
    loop {
        let (&byte, rest) = data.split_first()?;
        *data = rest;
        value = value.saturating_add(byte as u32);
        if byte != 0xFF {
            return Some(value);
        }
    }
}

/// `None` for a type not interpreted here and for a malformed payload.
fn parse_payload(payload_type: u32, p: &[u8]) -> Option<SeiMessage> {
    match payload_type {
        4 => {
            let (&country_code, mut payload) = p.split_first()?;
            let mut country_code_extension = None;
            if country_code == 0xFF {
                let (&extension, rest) = payload.split_first()?;
                country_code_extension = Some(extension);
                payload = rest;
            }
            Some(SeiMessage::UserDataRegistered {
                country_code,
                country_code_extension,
                payload: payload.to_vec(),
            })
        }
        5 => {
            let (uuid, payload) = p.split_first_chunk::<16>()?;
            Some(SeiMessage::UserDataUnregistered {
                uuid: *uuid,
                payload: payload.to_vec(),
            })
        }
        6 => parse_bits(p, |r| {
            Some(SeiMessage::RecoveryPoint(RecoveryPoint {
                recovery_poc_cnt: r.read_se().ok()?,
                exact_match: flag(r)?,
                broken_link: flag(r)?,
            }))
        }),
        47 => parse_bits(p, |r| {
            if flag(r)? {
                return Some(SeiMessage::DisplayOrientation(None));
            }
            Some(SeiMessage::DisplayOrientation(Some(DisplayOrientation {
                hor_flip: flag(r)?,
                ver_flip: flag(r)?,
                anticlockwise_rotation: r.read_bits(16).ok()? as u16,
                persistence: flag(r)?,
            })))
        }),
        132 => {
            let (&hash_type, p) = p.split_first()?;
            Some(SeiMessage::PictureHash(match hash_type {
                0 => PictureHash::Md5(components(p)?),
                1 => PictureHash::Crc(map_vec(components(p)?, u16::from_be_bytes)),
                2 => PictureHash::Checksum(map_vec(components(p)?, u32::from_be_bytes)),
                _ => return None,
            }))
        }
        136 => parse_bits(p, |r| {
            let count = r.read_bits(2).ok()?;
            let timestamps = (0..count).map(|_| {
                Some(if flag(r)? {
                    Some(parse_clock_timestamp(r)?)
                } else {
                    None
                })
            });
            Some(SeiMessage::TimeCode(timestamps.collect::<Option<_>>()?))
        }),
        137 if p.len() >= 24 => {
            let xy = |at: usize| (be16(p, at), be16(p, at + 2));
            Some(SeiMessage::MasteringDisplay(MasteringDisplay {
                primaries: [xy(0), xy(4), xy(8)],
                white_point: xy(12),
                max_luminance: be32(p, 16),
                min_luminance: be32(p, 20),
            }))
        }
        144 if p.len() >= 4 => Some(SeiMessage::ContentLightLevel(ContentLightLevel {
            max_content_light_level: be16(p, 0),
            max_pic_average_light_level: be16(p, 2),
        })),
        147 => p.first().map(|&t| SeiMessage::AlternativeTransfer(t)),
        148 if p.len() >= 8 => Some(SeiMessage::AmbientViewing(AmbientViewing {
            illuminance: be32(p, 0),
            light: (be16(p, 4), be16(p, 6)),
        })),
        _ => None,
    }
}

fn be16(p: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([p[at], p[at + 1]])
}

fn be32(p: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([p[at], p[at + 1], p[at + 2], p[at + 3]])
}

/// Run a bit-level payload parser, rejecting a payload it read past the end
/// of (the reader itself returns zeros there).
fn parse_bits(
    payload: &[u8],
    parse: impl FnOnce(&mut BitstreamReader) -> Option<SeiMessage>,
) -> Option<SeiMessage> {
    let mut r = BitstreamReader::new(payload);
    let message = parse(&mut r)?;
    let (byte, bit) = r.position();
    (byte * 8 + bit as usize <= payload.len() * 8).then_some(message)
}

fn flag(r: &mut BitstreamReader) -> Option<bool> {
    r.read_bit().ok().map(|b| b == 1)
}

/// The hash's components, `N` bytes each: three, or one for monochrome. The
/// payload does not say which, so go by its size.
fn components<const N: usize>(p: &[u8]) -> Option<Vec<[u8; N]>> {
    let count = if p.len() >= 3 * N { 3 } else { 1 };
    let hashes: Vec<[u8; N]> = p.as_chunks::<N>().0.iter().take(count).copied().collect();
    (hashes.len() == count).then_some(hashes)
}

fn map_vec<T, U>(v: Vec<T>, f: impl Fn(T) -> U) -> Vec<U> {
    v.into_iter().map(f).collect()
}

fn parse_clock_timestamp(r: &mut BitstreamReader) -> Option<ClockTimestamp> {
    let units_field_based = flag(r)?;
    let counting_type = r.read_bits(5).ok()? as u8;
    let full_timestamp = flag(r)?;
    let discontinuity = flag(r)?;
    let cnt_dropped = flag(r)?;
    let n_frames = r.read_bits(9).ok()? as u16;
    let (mut seconds, mut minutes, mut hours) = (None, None, None);
    // With a full timestamp the three are coded without their flags.
    if full_timestamp || flag(r)? {
        seconds = Some(r.read_bits(6).ok()? as u8);
        if full_timestamp || flag(r)? {
            minutes = Some(r.read_bits(6).ok()? as u8);
            if full_timestamp || flag(r)? {
                hours = Some(r.read_bits(5).ok()? as u8);
            }
        }
    }
    let time_offset = match r.read_bits(5).ok()? {
        0 => 0,
        length => {
            // i(v): sign-extend from `length` bits.
            let unused = 32 - length;
            ((r.read_bits(length as u8).ok()? << unused) as i32) >> unused
        }
    };
    Some(ClockTimestamp {
        units_field_based,
        counting_type,
        discontinuity,
        cnt_dropped,
        n_frames,
        seconds,
        minutes,
        hours,
        time_offset,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pack (value, bits) fields into a payload, zero-padded to a byte.
    fn pack(fields: &[(u32, u32)]) -> Vec<u8> {
        let bits: Vec<u8> = fields
            .iter()
            .flat_map(|&(v, n)| (0..n).rev().map(move |i| (v >> i & 1) as u8))
            .collect();
        bits.chunks(8)
            .map(|c| c.iter().enumerate().fold(0, |a, (i, b)| a | b << (7 - i)))
            .collect()
    }

    fn nal(messages: &[(u32, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(payload_type, payload) in messages {
            for mut v in [payload_type, payload.len() as u32] {
                while v >= 255 {
                    out.push(255);
                    v -= 255;
                }
                out.push(v as u8);
            }
            out.extend_from_slice(payload);
        }
        out.push(0x80);
        out
    }

    fn one(payload_type: u32, payload: &[u8]) -> SeiMessage {
        let mut messages = parse_sei(&nal(&[(payload_type, payload)]));
        assert_eq!(messages.len(), 1);
        messages.remove(0)
    }

    #[test]
    fn splits_messages() {
        // Payload ending in zeros or 0x80, an empty payload, and a type and
        // a size above 255.
        let long = vec![7u8; 600];
        let messages: [(u32, &[u8]); 4] = [(1, &[1, 0, 0]), (3, &[]), (300, &long), (2, &[0x80])];
        let mut rbsp = nal(&messages);
        let expected = messages.map(|(payload_type, p)| SeiMessage::Other {
            payload_type,
            payload: p.to_vec(),
        });
        assert_eq!(parse_sei(&rbsp), expected);
        // Zero bytes after the trailing bits.
        rbsp.extend([0, 0]);
        assert_eq!(parse_sei(&rbsp), expected);
    }

    #[test]
    fn damaged_nal_units() {
        for rbsp in [
            &[][..],
            &[0x80],
            &[0, 0],
            &[255, 255],
            &[5],
            &[144, 4, 1, 2],
        ] {
            let messages = parse_sei(rbsp);
            assert!(messages.len() <= 1, "{rbsp:?}: {messages:?}");
        }
        // The message before a truncated one survives.
        let mut rbsp = nal(&[(147, &[18]), (5, &[0; 40])]);
        rbsp.truncate(20);
        assert_eq!(parse_sei(&rbsp), [SeiMessage::AlternativeTransfer(18)]);
    }

    #[test]
    fn short_payloads_stay_raw() {
        for (payload_type, full) in [
            (4, 1),
            (5, 16),
            (6, 1),
            (47, 3),
            (132, 17),
            (136, 6),
            (137, 24),
            (144, 4),
            (147, 1),
            (148, 8),
        ] {
            let mut payload = vec![0x40; full];
            match payload_type {
                132 => payload[0] = 0,    // MD5
                136 => payload[0] = 0x60, // one timestamp, coded
                _ => {}
            }
            let is_raw = |m: &SeiMessage| matches!(m, SeiMessage::Other { .. });
            assert!(!is_raw(&one(payload_type, &payload)), "type {payload_type}");
            payload.pop();
            assert!(is_raw(&one(payload_type, &payload)), "type {payload_type}");
        }
        assert!(matches!(one(132, &[9; 49]), SeiMessage::Other { .. }));
    }

    #[test]
    fn recovery_point_and_orientation() {
        // se(-3) = 00111.
        assert_eq!(
            one(6, &pack(&[(0b00111, 5), (1, 1), (0, 1), (1, 1)])),
            SeiMessage::RecoveryPoint(RecoveryPoint {
                recovery_poc_cnt: -3,
                exact_match: true,
                broken_link: false,
            })
        );
        assert_eq!(
            one(47, &pack(&[(0, 1), (1, 1), (0, 1), (0x4000, 16), (1, 1)])),
            SeiMessage::DisplayOrientation(Some(DisplayOrientation {
                hor_flip: true,
                ver_flip: false,
                anticlockwise_rotation: 0x4000,
                persistence: true,
            }))
        );
        assert_eq!(one(47, &[0xC0]), SeiMessage::DisplayOrientation(None));
    }

    #[test]
    fn time_code() {
        let full = [(1, 1), (0, 1), (4, 5), (1, 1), (0, 1), (1, 1), (29, 9)];
        let mut fields = vec![(3, 2)];
        fields.extend(full);
        // 12:34:56, offset -2 in 4 bits.
        fields.extend([(56, 6), (34, 6), (12, 5), (4, 5), (0b1110, 4)]);
        // Not coded.
        fields.push((0, 1));
        // Seconds only, no offset.
        fields.extend([(1, 1), (1, 1), (0, 5), (0, 1), (1, 1), (0, 1), (3, 9)]);
        fields.extend([(1, 1), (7, 6), (0, 1), (0, 5)]);
        let first = ClockTimestamp {
            units_field_based: false,
            counting_type: 4,
            discontinuity: false,
            cnt_dropped: true,
            n_frames: 29,
            seconds: Some(56),
            minutes: Some(34),
            hours: Some(12),
            time_offset: -2,
        };
        let third = ClockTimestamp {
            units_field_based: true,
            counting_type: 0,
            discontinuity: true,
            cnt_dropped: false,
            n_frames: 3,
            seconds: Some(7),
            minutes: None,
            hours: None,
            time_offset: 0,
        };
        assert_eq!(
            one(136, &pack(&fields)),
            SeiMessage::TimeCode(vec![Some(first), None, Some(third)])
        );
    }

    #[test]
    fn picture_hash_component_count() {
        let hash = |p: &[u8]| match one(132, p) {
            SeiMessage::PictureHash(h) => h,
            m => panic!("{m:?}"),
        };
        assert_eq!(hash(&[1, 0x12, 0x34]), PictureHash::Crc(vec![0x1234]));
        assert_eq!(
            hash(&[1, 0, 1, 0, 2, 0, 3]),
            PictureHash::Crc(vec![1, 2, 3])
        );
        assert_eq!(hash(&[2, 0, 0, 1, 0]), PictureHash::Checksum(vec![256]));
        assert!(matches!(hash(&[0; 49]), PictureHash::Md5(h) if h.len() == 3));
    }

    #[test]
    fn registered_user_data() {
        assert_eq!(
            one(4, &[0xB5, 0, 0x3C]),
            SeiMessage::UserDataRegistered {
                country_code: 0xB5,
                country_code_extension: None,
                payload: vec![0, 0x3C],
            }
        );
        assert_eq!(
            one(4, &[0xFF, 9, 1]),
            SeiMessage::UserDataRegistered {
                country_code: 0xFF,
                country_code_extension: Some(9),
                payload: vec![1],
            }
        );
    }
}
