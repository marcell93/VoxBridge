//! Streaming frame assembly for VAD / pipeline stages.

/// Accumulates mono samples and yields fixed-size frames without dropping remainders.
use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct FrameBuffer {
    buf: Vec<f32>,
    frame_len: usize,
}

impl Default for FrameBuffer {
    fn default() -> Self {
        Self::new(1)
    }
}

impl FrameBuffer {
    pub fn new(frame_len: usize) -> Self {
        Self {
            buf: Vec::with_capacity(frame_len.max(1)),
            frame_len: frame_len.max(1),
        }
    }

    pub fn frame_len(&self) -> usize {
        self.frame_len
    }

    pub fn pending(&self) -> usize {
        self.buf.len()
    }

    /// Push samples and return all complete frames produced.
    pub fn push(&mut self, samples: &[f32]) -> Vec<Vec<f32>> {
        let mut frames = Vec::with_capacity((self.pending() + samples.len()) / self.frame_len);
        let mut rest = samples;
        // Only copy the unfinished frame into the carry buffer. Draining the
        // front of an entire backlog for each frame moves the tail repeatedly.
        if !self.buf.is_empty() {
            let n = (self.frame_len - self.pending()).min(rest.len());
            self.buf.extend_from_slice(&rest[..n]);
            rest = &rest[n..];
            if self.buf.len() == self.frame_len {
                frames.push(std::mem::take(&mut self.buf));
            }
        }
        let chunks = rest.chunks_exact(self.frame_len);
        self.buf.extend_from_slice(chunks.remainder());
        frames.extend(chunks.map(<[f32]>::to_vec));
        frames
    }

    pub fn clear(&mut self) {
        self.buf.clear();
    }
}

/// Ring-like preroll that keeps the last N samples before speech onset.
#[derive(Debug, Clone)]
pub struct PrerollBuffer {
    buf: VecDeque<f32>,
    capacity: usize,
}

impl PrerollBuffer {
    pub fn new(capacity_samples: usize) -> Self {
        Self {
            buf: VecDeque::with_capacity(capacity_samples.max(1)),
            capacity: capacity_samples.max(1),
        }
    }

    pub fn push(&mut self, samples: &[f32]) {
        let tail = &samples[samples.len().saturating_sub(self.capacity)..];
        let overflow = (self.buf.len() + tail.len()).saturating_sub(self.capacity);
        self.buf.drain(..overflow);
        self.buf.extend(tail.iter().copied());
    }

    pub fn take(&mut self) -> Vec<f32> {
        self.buf.drain(..).collect()
    }

    pub fn clear(&mut self) {
        self.buf.clear();
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_buffer_keeps_remainder() {
        let mut fb = FrameBuffer::new(4);
        let f1 = fb.push(&[1.0, 2.0, 3.0]);
        assert!(f1.is_empty());
        assert_eq!(fb.pending(), 3);
        let f2 = fb.push(&[4.0, 5.0]);
        assert_eq!(f2.len(), 1);
        assert_eq!(f2[0], vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(fb.pending(), 1);
    }

    #[test]
    fn arbitrary_input_splits_reassemble_the_same_audio() {
        let pcm: Vec<_> = (0..128_003).map(|n| n as f32).collect();
        for size in [19, 319, 320, 1600, 4097, pcm.len()] {
            let mut fb = FrameBuffer::new(320);
            let frames: Vec<_> = pcm.chunks(size).flat_map(|part| fb.push(part)).collect();
            assert_eq!(frames.len(), 400);
            assert_eq!(frames.concat(), pcm[..128_000]);
            assert_eq!(fb.pending(), 3);
            assert!(fb.buf.capacity() <= 320);
        }
        assert_eq!(FrameBuffer::default().push(&[0.2]), vec![vec![0.2]]);
    }

    #[test]
    fn preroll_keeps_tail_only() {
        let mut p = PrerollBuffer::new(4);
        p.push(&[1.0, 2.0, 3.0]);
        p.push(&[4.0, 5.0, 6.0]);
        assert_eq!(p.take(), vec![3.0, 4.0, 5.0, 6.0]);
        assert!(p.is_empty());
        p.push(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        p.push(&[6.0]);
        assert_eq!(p.take(), vec![3.0, 4.0, 5.0, 6.0]);
    }
}
