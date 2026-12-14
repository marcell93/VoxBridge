//! Streaming frame assembly for VAD / pipeline stages.

/// Accumulates mono samples and yields fixed-size frames without dropping remainders.
#[derive(Debug, Default, Clone)]
pub struct FrameBuffer {
    buf: Vec<f32>,
    frame_len: usize,
}

impl FrameBuffer {
    pub fn new(frame_len: usize) -> Self {
        Self {
            buf: Vec::with_capacity(frame_len.max(1) * 2),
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
        self.buf.extend_from_slice(samples);
        let mut frames = Vec::new();
        while self.buf.len() >= self.frame_len {
            let frame: Vec<f32> = self.buf.drain(..self.frame_len).collect();
            frames.push(frame);
        }
        frames
    }

    pub fn clear(&mut self) {
        self.buf.clear();
    }
}

/// Ring-like preroll that keeps the last N samples before speech onset.
#[derive(Debug, Clone)]
pub struct PrerollBuffer {
    buf: Vec<f32>,
    capacity: usize,
}

impl PrerollBuffer {
    pub fn new(capacity_samples: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity_samples.max(1)),
            capacity: capacity_samples.max(1),
        }
    }

    pub fn push(&mut self, samples: &[f32]) {
        self.buf.extend_from_slice(samples);
        if self.buf.len() > self.capacity {
            let overflow = self.buf.len() - self.capacity;
            self.buf.drain(..overflow);
        }
    }

    pub fn take(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.buf)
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
    fn preroll_keeps_tail_only() {
        let mut p = PrerollBuffer::new(4);
        p.push(&[1.0, 2.0, 3.0]);
        p.push(&[4.0, 5.0, 6.0]);
        assert_eq!(p.take(), vec![3.0, 4.0, 5.0, 6.0]);
    }
}
