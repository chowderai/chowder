//! Native push/credit accounting for the media_ranges wire contract.
//!
//! The client streams source bytes in order; the server directs where the
//! stream starts and how far it may run with `stream` directives, may queue
//! further disjoint ranges to follow it with `range` directives, and returns
//! results; the client returns result credits through acknowledgements. This owns protocol state only: no
//! scheduler, thread, spool, or source authority. Native client/server owners
//! share it; interoperability probes compile this same module.

use std::collections::VecDeque;

pub const READ_SIZE: usize = 256 * 1024;
/// Decoder cursor locality bound, independent of the wire-frame bound.
pub const READAHEAD: usize = 5 * 1024 * 1024;
/// How far past the furthest decoder read the client may stream. It bounds the
/// server spool's lead over demand and keeps the link busy across round trips.
pub const PUSH_AHEAD: u64 = 128 * 1024 * 1024;
pub const RESULT_CREDITS: usize = 4;
/// Ranges the server may queue behind the current stream.
pub const MAX_QUEUED_RANGES: usize = 64;

/// One server directive: stream from `offset`; bytes below `until` may be sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stream {
    pub offset: u64,
    pub until: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Received {
    Acknowledgement,
    /// The next expected bytes of the current stream.
    Data,
    /// Bytes from a stream the server has since redirected. Every byte at a
    /// given offset of a pinned source is identical, so dropping is safe.
    Stale,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Send {
    Now,
    /// The frame is next, but the server has not granted room for it yet.
    Wait,
    /// The frame belongs to a stream the server has redirected.
    Stale,
}

#[derive(Debug)]
pub struct MediaProtocol {
    size: u64,
    byte_budget: u64,
    transferred: u64,
    stream: Option<Stream>,
    /// Where `stream` began: its bytes before `stream.offset` have been sent
    /// (client) or received (server).
    started: u64,
    /// Ranges to stream after `stream`, strictly increasing and disjoint.
    queue: VecDeque<Stream>,
    credits: usize,
    outstanding: usize,
    finished: bool,
}

impl MediaProtocol {
    pub fn new(size: u64, credits: usize) -> Result<Self, &'static str> {
        if size == 0 || size > i64::MAX as u64 || !(1..=RESULT_CREDITS).contains(&credits) {
            return Err("invalid incremental media transport limits");
        }
        Ok(Self {
            size,
            // A sequential push moves each byte once. Repositioning and frames
            // dropped after a redirect still count: this is an abuse bound.
            byte_budget: size.saturating_mul(4).max(8 * 1024 * 1024),
            transferred: 0,
            stream: None,
            started: 0,
            queue: VecDeque::new(),
            credits,
            outstanding: 0,
            finished: false,
        })
    }

    fn open(&self) -> Result<(), &'static str> {
        if self.finished {
            Err("media exchange already completed")
        } else {
            Ok(())
        }
    }

    /// Adopt a stream directive (server when sending, client when receiving).
    pub fn direct(&mut self, offset: u64, until: u64) -> Result<Stream, &'static str> {
        self.open()?;
        if offset >= self.size || until <= offset || until > self.size {
            return Err("invalid media stream directive");
        }
        let stream = Stream { offset, until };
        self.stream = Some(stream);
        self.started = offset;
        self.queue.clear();
        Ok(stream)
    }

    /// Extend the last issued range's limit without moving it. Extensions carry
    /// no offset: the server's received position lags what is already in flight.
    pub fn grant(&mut self, until: u64) -> Result<Stream, &'static str> {
        self.open()?;
        if self.stream.is_none() {
            return Err("media grant before stream directive");
        }
        if until > self.size {
            return Err("invalid media stream grant");
        }
        let tail = match self.queue.back_mut() {
            Some(tail) => tail,
            None => self.stream.as_mut().expect("checked above"),
        };
        tail.until = tail.until.max(until);
        Ok(*tail)
    }

    /// Queue a range to stream once everything issued before it is sent. It
    /// must start strictly after the last issued range ends.
    pub fn append(&mut self, offset: u64, until: u64) -> Result<Stream, &'static str> {
        self.open()?;
        let tail = self.tail().ok_or("media range before stream directive")?;
        if offset <= tail.until
            || until <= offset
            || until > self.size
            || self.queue.len() >= MAX_QUEUED_RANGES
        {
            return Err("invalid media range directive");
        }
        let range = Stream { offset, until };
        self.queue.push_back(range);
        Ok(range)
    }

    /// Move to the next queued range once the current one is fully sent
    /// (client) or received (server).
    pub fn advance(&mut self) -> Option<Stream> {
        let stream = self.stream.as_mut()?;
        if stream.offset < stream.until {
            return None;
        }
        *stream = self.queue.pop_front()?;
        self.started = stream.offset;
        Some(*stream)
    }

    pub fn stream(&self) -> Option<Stream> {
        self.stream
    }

    /// The last issued range: the tail of the queue, else the current stream.
    pub fn tail(&self) -> Option<Stream> {
        self.queue.back().copied().or(self.stream)
    }

    pub fn queued(&self) -> usize {
        self.queue.len()
    }

    /// Server: the issued bytes that arrive before `offset` does, when the
    /// issued ranges will stream it; 0 when the current range has already
    /// delivered it (received, perhaps not yet written to the spool).
    pub fn ahead_of(&self, offset: u64) -> Option<u64> {
        let stream = self.stream?;
        if self.started <= offset && offset < stream.offset {
            return Some(0);
        }
        let mut ahead = 0_u64;
        for range in std::iter::once(&stream).chain(self.queue.iter()) {
            if range.offset <= offset && offset < range.until {
                return Some(ahead + (offset - range.offset));
            }
            ahead += range.until.saturating_sub(range.offset);
        }
        None
    }

    /// Bytes issued but not yet streamed.
    pub fn outstanding_bytes(&self) -> u64 {
        self.stream
            .iter()
            .chain(self.queue.iter())
            .map(|range| range.until.saturating_sub(range.offset))
            .sum()
    }

    /// Client: the length of a frame's prefix that ends the current stream,
    /// when the frame straddles its end. Every issued byte is then sent
    /// although ranges end anywhere; the rest waits for a grant (or is
    /// dropped when the next queued range starts).
    pub fn cut(&self, offset: u64, length: usize) -> Option<usize> {
        let stream = self.stream?;
        (offset == stream.offset && offset < stream.until && offset + length as u64 > stream.until)
            .then(|| (stream.until - offset) as usize)
    }

    fn frame(&self, offset: u64, length: usize) -> Result<(), &'static str> {
        if length == 0 || length > READ_SIZE || offset >= self.size {
            return Err("invalid media byte frame");
        }
        if length as u64 > self.size - offset {
            return Err("invalid media byte frame");
        }
        Ok(())
    }

    /// Client: classify the next frame read from the source.
    pub fn sendable(&self, offset: u64, length: usize) -> Result<Send, &'static str> {
        self.open()?;
        self.frame(offset, length)?;
        let stream = self.stream.ok_or("media frame before stream directive")?;
        Ok(if offset != stream.offset {
            Send::Stale
        } else if offset + length as u64 > stream.until {
            Send::Wait
        } else {
            Send::Now
        })
    }

    /// Client: record a frame handed to transport after `sendable` returned Now.
    pub fn sent(&mut self, length: usize) -> Result<(), &'static str> {
        let stream = self
            .stream
            .as_mut()
            .ok_or("media frame before stream directive")?;
        if stream.offset + length as u64 > stream.until {
            return Err("media frame exceeds stream grant");
        }
        stream.offset += length as u64;
        Ok(())
    }

    /// Server: account one received upload row. Called only after validating
    /// the Arrow schema, one-row cardinality, non-null values and message size.
    pub fn receive(&mut self, offset: i64, data: &[u8]) -> Result<Received, &'static str> {
        self.open()?;
        if offset == -1 {
            if self.outstanding == 0 || !data.is_empty() {
                return Err("invalid media result acknowledgement");
            }
            self.outstanding -= 1;
            return Ok(Received::Acknowledgement);
        }
        if offset < 0 {
            return Err("invalid media byte frame");
        }
        let offset = offset as u64;
        self.frame(offset, data.len())?;
        if self.stream.is_none() {
            return Err("unsolicited media byte frame");
        }
        self.transferred += data.len() as u64;
        if self.transferred > self.byte_budget {
            return Err("media transfer budget exceeded");
        }
        if self.queue.front().is_some_and(|next| next.offset == offset) {
            self.advance();
        }
        let stream = self.stream.as_mut().expect("checked above");
        if offset != stream.offset {
            return Ok(Received::Stale);
        }
        // The grant is advisory for the server: it paces the client, while the
        // byte budget and source size bound what the server will accept.
        stream.offset += data.len() as u64;
        Ok(Received::Data)
    }

    pub fn can_publish(&self) -> bool {
        !self.finished && self.outstanding < self.credits
    }

    pub fn drained(&self) -> bool {
        self.outstanding == 0
    }

    /// Reserve a credit immediately before handing a batch to transport.
    /// A send failure terminates the RPC; it must not become successful EOF.
    pub fn publish(&mut self) -> Result<(), &'static str> {
        self.open()?;
        if !self.can_publish() {
            return Err("media result credits exhausted");
        }
        self.outstanding += 1;
        Ok(())
    }

    /// Successful transport completion waits for *all* result acknowledgements.
    /// Semantic media/transcription receipts remain separate validation layers.
    pub fn finish(&mut self) -> Result<(), &'static str> {
        self.open()?;
        if !self.drained() {
            return Err("media exchange has outstanding work");
        }
        self.finished = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_and_directives_are_bounded_without_overflow() {
        for credits in [0, RESULT_CREDITS + 1, usize::MAX] {
            assert!(MediaProtocol::new(10, credits).is_err());
        }
        assert!(MediaProtocol::new(0, 1).is_err());
        assert!(MediaProtocol::new(u64::MAX, 1).is_err());
        let mut state = MediaProtocol::new(10, 1).unwrap();
        for (offset, until) in [(10, 11), (0, 0), (5, 5), (5, 4), (0, 11), (u64::MAX, 1)] {
            assert!(state.direct(offset, until).is_err());
        }
        assert_eq!(
            state.direct(9, 10).unwrap(),
            Stream {
                offset: 9,
                until: 10
            }
        );
    }

    #[test]
    fn frames_require_a_directive_and_valid_bounds() {
        let mut state = MediaProtocol::new(10, 1).unwrap();
        assert!(state.receive(0, b"a").is_err());
        assert!(state.sendable(0, 1).is_err());
        assert!(state.grant(5).is_err());
        state.direct(0, 10).unwrap();
        for (offset, data) in [
            (-2, &b"a"[..]),
            (0, &b""[..]),
            (9, &b"ab"[..]),
            (10, &b"a"[..]),
        ] {
            assert!(state.receive(offset, data).is_err());
        }
        assert!(state.receive(0, &vec![0; READ_SIZE + 1]).is_err());
    }

    #[test]
    fn client_sends_only_the_next_granted_frame() {
        let mut state = MediaProtocol::new(10, 1).unwrap();
        state.direct(0, 4).unwrap();
        assert_eq!(state.sendable(0, 4).unwrap(), Send::Now);
        assert_eq!(state.sendable(0, 5).unwrap(), Send::Wait);
        assert_eq!(state.sendable(4, 1).unwrap(), Send::Stale);
        state.sent(4).unwrap();
        assert_eq!(state.sendable(4, 1).unwrap(), Send::Wait);
        assert!(state.sent(1).is_err());
        // A grant extends the limit without moving the stream; it never shrinks.
        state.grant(10).unwrap();
        state.grant(6).unwrap();
        assert_eq!(
            state.stream().unwrap(),
            Stream {
                offset: 4,
                until: 10
            }
        );
        assert_eq!(state.sendable(4, 6).unwrap(), Send::Now);
        assert!(state.grant(11).is_err());
        // Redirecting makes the old stream's pending frame stale.
        state.direct(8, 10).unwrap();
        assert_eq!(state.sendable(4, 6).unwrap(), Send::Stale);
        assert_eq!(state.sendable(8, 2).unwrap(), Send::Now);
    }

    #[test]
    fn queued_ranges_follow_the_stream_in_order_on_both_sides() {
        let mut client = MediaProtocol::new(100, 1).unwrap();
        let mut server = MediaProtocol::new(100, 1).unwrap();
        for state in [&mut client, &mut server] {
            assert!(state.append(20, 30).is_err(), "a range needs a stream");
            state.direct(0, 10).unwrap();
            // Ranges are strictly after the tail, non-empty and in bounds.
            for (offset, until) in [(10, 20), (5, 20), (20, 20), (90, 101)] {
                assert!(state.append(offset, until).is_err());
            }
            state.append(20, 30).unwrap();
            state.append(50, 60).unwrap();
            // A grant extends the tail, not the current stream.
            assert_eq!(
                state.grant(64).unwrap(),
                Stream {
                    offset: 50,
                    until: 64
                }
            );
            assert_eq!(
                state.stream().unwrap(),
                Stream {
                    offset: 0,
                    until: 10
                }
            );
            assert_eq!(state.outstanding_bytes(), 10 + 10 + 14);
            // Bytes ahead of an offset count every issued range before it.
            assert_eq!(state.ahead_of(55), Some(10 + 10 + 5));
            assert_eq!(state.ahead_of(40), None);
            assert_eq!(state.ahead_of(64), None);
        }
        // The client cuts the frame straddling the current end, then advances.
        assert_eq!(client.cut(0, 16), Some(10));
        assert_eq!(client.cut(0, 10), None, "the frame ends the range exactly");
        assert_eq!(client.cut(4, 16), None, "only the stream's next frame");
        assert_eq!(client.advance(), None, "the current stream is unsent");
        client.sent(10).unwrap();
        assert_eq!(
            client.advance(),
            Some(Stream {
                offset: 20,
                until: 30
            })
        );
        assert_eq!(client.sendable(20, 10).unwrap(), Send::Now);
        // The server advances when the next range's first bytes arrive. Bytes
        // the current range has delivered are ahead of nothing (they may not
        // have reached the spool yet; a read there must not reposition).
        assert_eq!(server.receive(0, &[0; 4]).unwrap(), Received::Data);
        assert_eq!(server.ahead_of(2), Some(0));
        assert_eq!(server.ahead_of(4), Some(0));
        assert_eq!(server.ahead_of(6), Some(2));
        assert_eq!(server.receive(4, &[0; 6]).unwrap(), Received::Data);
        assert_eq!(server.receive(20, &[0; 10]).unwrap(), Received::Data);
        assert_eq!(server.receive(40, &[0; 4]).unwrap(), Received::Stale);
        assert_eq!(server.receive(50, &[0; 14]).unwrap(), Received::Data);
        assert_eq!(server.outstanding_bytes(), 0);
        // A reposition discards the queue.
        server.append(70, 80).unwrap();
        server.direct(90, 100).unwrap();
        assert_eq!(server.queued(), 0);
        assert_eq!(
            server.tail().unwrap(),
            Stream {
                offset: 90,
                until: 100
            }
        );
        let mut full = MediaProtocol::new(1000, 1).unwrap();
        full.direct(0, 1).unwrap();
        for k in 0..MAX_QUEUED_RANGES as u64 {
            full.append(2 + 2 * k, 3 + 2 * k).unwrap();
        }
        assert!(full.append(500, 501).is_err(), "the queue is bounded");
    }

    #[test]
    fn server_accepts_the_stream_in_order_and_drops_redirected_frames() {
        let mut state = MediaProtocol::new(20, 1).unwrap();
        state.direct(0, 20).unwrap();
        assert_eq!(state.receive(0, b"abcd").unwrap(), Received::Data);
        assert_eq!(state.receive(8, b"x").unwrap(), Received::Stale);
        assert_eq!(state.receive(4, b"efgh").unwrap(), Received::Data);
        state.direct(16, 20).unwrap();
        assert_eq!(state.receive(8, b"ijkl").unwrap(), Received::Stale);
        assert_eq!(state.receive(16, b"qrst").unwrap(), Received::Data);
        assert_eq!(state.stream().unwrap().offset, 20);
    }

    #[test]
    fn acknowledgements_interleave_with_the_stream() {
        let mut state = MediaProtocol::new(10, 2).unwrap();
        state.publish().unwrap();
        state.direct(0, 10).unwrap();
        assert_eq!(state.receive(-1, b"").unwrap(), Received::Acknowledgement);
        assert_eq!(state.receive(0, b"abc").unwrap(), Received::Data);
        assert!(state.receive(-1, b"").is_err());
        state.finish().unwrap();
    }

    #[test]
    fn credits_replenish_individually_and_completion_is_terminal() {
        let mut state = MediaProtocol::new(10, 4).unwrap();
        for _ in 0..4 {
            state.publish().unwrap();
        }
        assert!(state.publish().is_err());
        state.receive(-1, b"").unwrap();
        state.publish().unwrap();
        assert!(state.finish().is_err());
        for _ in 0..4 {
            state.receive(-1, b"").unwrap();
        }
        state.finish().unwrap();
        assert!(state.publish().is_err());
        assert!(state.direct(0, 1).is_err());
        assert!(state.receive(-1, b"").is_err());
        assert!(state.finish().is_err());
    }

    #[test]
    fn redirected_and_repeated_bytes_count_towards_the_budget() {
        let size = READ_SIZE as u64;
        let mut state = MediaProtocol::new(size, 1).unwrap();
        let bytes = vec![0; READ_SIZE];
        for _ in 0..8 * 1024 * 1024 / READ_SIZE {
            state.direct(0, size).unwrap();
            state.receive(0, &bytes).unwrap();
        }
        state.direct(0, size).unwrap();
        assert_eq!(
            state.receive(0, &bytes).unwrap_err(),
            "media transfer budget exceeded"
        );
        let large = MediaProtocol::new(100 * 1024 * 1024, 1).unwrap();
        assert_eq!(large.byte_budget, 400 * 1024 * 1024);
    }
}
