//! Decode an H.265 bitstream and display frames in a window.
//!
//! Usage: cargo run --example play -- <input.h265> [--fps N] [--loop] [--threads N]
//!
//! Streams decode: feeds NALs incrementally, lets the decoder's
//! display-order mode release frames in display order, then displays each
//! frame at the specified rate.
//! Colours follow the stream's description (matrix, range); HDR video (PQ,
//! HLG) is tone-mapped to SDR.
//! Press Escape to quit. With --loop, playback repeats from the beginning.
//! Decodes on all cores by default (`Decoder::with_threads`); `--threads 1`
//! decodes on the calling thread.

mod color;

use color::{Converter, Params};
use minifb::{Key, Window, WindowOptions};
use rust_h265::decoder::{Decoder, Frame};
use rust_h265::nal::{NalUnit, parse_annex_b};
use std::time::{Duration, Instant};

/// Frames in display order, decoded on demand: the decoder's display-order
/// mode releases each frame once the stream's reorder limit allows it.
struct FrameSource<'a> {
    nals: Vec<NalUnit<'a>>,
    next_nal: usize,
    decoder: Decoder,
}

impl<'a> FrameSource<'a> {
    fn new(data: &'a [u8], threads: usize) -> Self {
        Self {
            nals: parse_annex_b(data),
            next_nal: 0,
            decoder: Decoder::new().with_display_order().with_threads(threads),
        }
    }

    fn next_frame(&mut self) -> Option<Frame> {
        loop {
            if let Some(f) = self.decoder.next_output() {
                return Some(f);
            }
            let Some(nal) = self.nals.get(self.next_nal) else {
                return self.decoder.flush();
            };
            if let Err(e) = self.decoder.decode_nal(nal) {
                eprintln!("Error decoding NAL {}: {:?}", self.next_nal, e);
            }
            self.next_nal += 1;
        }
    }
}

/// A frame ready for display.
struct Picture {
    pixels: Vec<u32>,
    width: usize,
    height: usize,
}

/// Converts frames for display, setting up again when the colour
/// description, HDR metadata or format changes.
struct Renderer {
    converter: Option<Converter>,
    threads: usize,
}

impl Renderer {
    fn render(&mut self, f: &Frame) -> Picture {
        let params = Params::of(f);
        if self.converter.as_ref().is_none_or(|c| c.params != params) {
            eprintln!("Colour: {}", params.describe());
            self.converter = None;
        }
        let converter = self.converter.get_or_insert_with(|| Converter::new(params));
        Picture {
            pixels: converter.convert(f, self.threads),
            width: f.width as usize,
            height: f.height as usize,
        }
    }
}

fn show(window: &mut Window, picture: &Picture) {
    window
        .update_with_buffer(&picture.pixels, picture.width, picture.height)
        .expect("failed to update window");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: play <input.h265> [--fps N] [--loop] [--threads N]");
        std::process::exit(1);
    }
    let input_path = &args[1];

    let mut fps_override: Option<f64> = None;
    let mut do_loop = false;
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--fps" => {
                i += 1;
                fps_override = args.get(i).and_then(|s| s.parse().ok());
            }
            "--loop" => do_loop = true,
            "--threads" => {
                i += 1;
                match args.get(i).and_then(|s| s.parse().ok()) {
                    Some(n) => threads = n,
                    None => eprintln!("--threads needs a number"),
                }
            }
            _ => eprintln!("Unknown option: {}", args[i]),
        }
        i += 1;
    }

    let h265_data = match std::fs::read(input_path) {
        Ok(data) => data,
        Err(e) => {
            eprintln!("Error: cannot read '{}': {}", input_path, e);
            std::process::exit(1);
        }
    };

    let mut source = FrameSource::new(&h265_data, threads);
    let Some(first) = source.next_frame() else {
        eprintln!("No frames decoded.");
        std::process::exit(1);
    };
    let (width, height) = (first.width as usize, first.height as usize);
    let mut renderer = Renderer {
        converter: None,
        threads,
    };
    let mut picture = renderer.render(&first);

    let fps = fps_override.unwrap_or(30.0);
    let fps_source = if fps_override.is_some() {
        "user override"
    } else {
        "default"
    };

    eprintln!(
        "Playing {} ({}x{}) at {} fps ({}) -- press Escape to quit",
        input_path, width, height, fps, fps_source
    );

    // Auto-scale small videos.
    let scale = if width <= 128 && height <= 128 {
        4
    } else if width <= 320 && height <= 240 {
        2
    } else {
        1
    };

    let mut window = Window::new(
        &format!("rust_h265 -- {} ({}x{})", input_path, width, height),
        width * scale,
        height * scale,
        WindowOptions {
            resize: true,
            scale_mode: minifb::ScaleMode::AspectRatioStretch,
            ..WindowOptions::default()
        },
    )
    .expect("failed to create window");

    let frame_duration = Duration::from_secs_f64(1.0 / fps);
    let mut last_frame_time = Instant::now();
    let mut frame_count = 0u64;

    // Display first frame.
    show(&mut window, &picture);
    frame_count += 1;

    'outer: loop {
        let Some(f) = source.next_frame() else {
            // End of stream.
            if do_loop {
                source = FrameSource::new(&h265_data, threads);
                eprintln!("Looping... ({} frames played)", frame_count);
                continue;
            }
            eprintln!("Finished ({} frames). Press Escape to quit.", frame_count);
            while window.is_open() && !window.is_key_down(Key::Escape) {
                show(&mut window, &picture);
                std::thread::sleep(Duration::from_millis(10));
            }
            break;
        };
        picture = renderer.render(&f);
        frame_count += 1;

        // Wait for frame timing.
        loop {
            if !window.is_open() || window.is_key_down(Key::Escape) {
                break 'outer;
            }
            let now = Instant::now();
            if now.duration_since(last_frame_time) >= frame_duration {
                last_frame_time = now;
                break;
            }
            window.update();
            std::thread::sleep(Duration::from_millis(1));
        }

        show(&mut window, &picture);
    }

    eprintln!("Played {} frames", frame_count);
}
