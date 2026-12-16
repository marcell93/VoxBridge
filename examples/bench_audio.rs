//! Repeatable CPU measurements without a sound card, network, or model weights.
use serde_json::{json, Value};
use std::{hint::black_box, time::Instant};
use voxbridge::audio::{
    bridge::downmix_and_resample,
    frame_buf::{FrameBuffer, PrerollBuffer},
};

const RUNS: usize = 101;
const FRAME: usize = 320; // 20 ms at 16 kHz

fn measure(mut work: impl FnMut()) -> Value {
    for _ in 0..5 {
        work();
    }
    let mut ns = [0u128; RUNS];
    for sample in &mut ns {
        let start = Instant::now();
        work();
        *sample = start.elapsed().as_nanos();
    }
    ns.sort_unstable();
    let percentile_us = |p: usize| ns[(RUNS * p).div_ceil(100) - 1] as f64 / 1000.0;
    json!({"p50_us": percentile_us(50), "p95_us": percentile_us(95)})
}

fn main() {
    // Same eight seconds for every run. Exclude signal synthesis from the timings.
    let pcm: Vec<_> = (0..8 * 22_050)
        .map(|i| (i as f32 * 0.04).sin() * 0.2)
        .collect();
    let mic = &pcm[..8 * 16_000];
    let results = json!({
        "runs": RUNS,
        "audio_seconds": 8,
        "framing_live": measure(|| {
            let mut frames = FrameBuffer::new(FRAME);
            let mut preroll = PrerollBuffer::new(12 * FRAME);
            for chunk in black_box(mic).chunks_exact(FRAME) {
                for frame in frames.push(chunk) {
                    preroll.push(&frame);
                }
            }
            black_box(preroll.take());
        }),
        "framing_backlog": measure(|| {
            black_box(FrameBuffer::new(FRAME).push(black_box(mic)));
        }),
        "tts_22050_to_16000": measure(|| {
            black_box(downmix_and_resample(black_box(&pcm), 1, 22_050, 16_000).unwrap());
        }),
    });
    println!("{results}");
}
