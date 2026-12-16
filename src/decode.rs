//! Model-independent token delivery for chat, SSE and benchmarks.
//! A rejected draft has already consumed a target draw. Never resample that position.

#[derive(Debug)]
pub enum Step {
    Serial(Vec<f32>),
    Accepted { token: u32, logits: Vec<f32> },
    // Includes EOS. The second position has been rolled back. No logits are
    // carried here so the consumer cannot accidentally sample a second time.
    Replay(u32),
}

impl Step {
    pub fn verified(draft: u32, target: u32, target_is_eos: bool, next_logits: Vec<f32>) -> Self {
        if draft == target && !target_is_eos {
            Step::Accepted {
                token: target,
                logits: next_logits,
            }
        } else {
            Step::Replay(target)
        }
    }
}

// Pair rollback can truncate a KV suffix, but cannot recover an evicted prefix
// or undo the corresponding recurrent eviction-memory update.
pub fn pair_fits(held: usize, sink: usize, window: usize) -> bool {
    sink.saturating_add(window).saturating_sub(held) >= 2
}

pub trait Decoder {
    type Error;
    fn sample_next_token(&self, logits: &[f32]) -> u32;
    fn is_eos(&self, token: u32) -> bool;
    fn step_decode_auto(&mut self, token: u32, allow_bonus: bool) -> Result<Step, Self::Error>;
}

pub struct Output {
    pub ids: Vec<u32>,
    pub passes: usize,
    pub length_limited: bool,
}

pub enum Mode {
    // A stop string or a tool boundary must be checked at each token.
    Chat { check_each_token: bool },
    // No follow-up session. Skip the final forward as in the original benchmark.
    Benchmark,
}

/// Calls the observer only with committed, non-EOS IDs. A rejected target
/// (including EOS) is consumed on the next iteration without any RNG call.
pub fn generate<D: Decoder>(
    model: &mut D,
    mut logits: Vec<f32>,
    limit: usize,
    mode: Mode,
    mut observe: impl FnMut(&[u32]) -> bool,
) -> Result<Output, D::Error> {
    let mut ids = Vec::new();
    let mut passes = 0;
    let mut replay = None;
    while ids.len() < limit {
        let token = replay
            .take()
            .unwrap_or_else(|| model.sample_next_token(&logits));
        if model.is_eos(token) {
            break;
        }
        ids.push(token);
        if ids.len() == limit && matches!(mode, Mode::Benchmark) {
            break;
        }
        let allow_bonus = ids.len() < limit
            && !matches!(
                mode,
                Mode::Chat {
                    check_each_token: true
                }
            );
        let step = model.step_decode_auto(token, allow_bonus)?;
        passes += 1;
        match step {
            Step::Serial(next) => logits = next,
            Step::Accepted {
                token,
                logits: next,
            } => {
                assert!(allow_bonus && !model.is_eos(token));
                ids.push(token);
                logits = next;
            }
            Step::Replay(target) => {
                assert!(allow_bonus);
                replay = Some(target);
            }
        }
        if !observe(&ids) {
            return Ok(Output {
                ids,
                passes,
                length_limited: false,
            });
        }
    }
    Ok(Output {
        length_limited: ids.len() == limit,
        ids,
        passes,
    })
}

/// Truncate at the first complete stop, including a match inside one token.
pub fn trim_stop(text: &mut String, stops: &[String]) -> bool {
    if let Some(pos) = stops
        .iter()
        .map(String::as_str)
        .chain(["<|im_end|>", "<|endoftext|>"])
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| text.find(stop))
        .min()
    {
        text.truncate(pos);
        true
    } else {
        false
    }
}

/// Commit only a UTF-8 prefix which cannot be part of a future stop.
/// At EOF, a partial stop is ordinary text.
pub fn stream_prefix<'a>(text: &'a str, stops: &[String], tools: bool, eof: bool) -> &'a str {
    let text = text.trim_end_matches('\u{FFFD}');
    if tools {
        if let Some((visible, _)) = text.split_once("<tool_call>") {
            return visible;
        }
    }
    if eof {
        return text;
    }
    let hold = stops
        .iter()
        .map(String::as_str)
        .chain(["<|im_end|>", "<|endoftext|>"])
        .chain(tools.then_some("<tool_call>"))
        .map(|stop| {
            stop.char_indices()
                .rev()
                .map(|(n, _)| n)
                .find(|&n| text.ends_with(&stop[..n]))
                .unwrap_or(0)
        })
        .max()
        .unwrap_or(0);
    &text[..text.len() - hold]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::VecDeque;

    struct Fake {
        draws: RefCell<VecDeque<u32>>,
        draft: u32,
        cache: Vec<u32>,
        proposals: usize,
        accepts: usize,
    }
    impl Fake {
        fn new(draws: &[u32], draft: u32) -> Self {
            Self {
                draws: RefCell::new(draws.iter().copied().collect()),
                draft,
                cache: vec![],
                proposals: 0,
                accepts: 0,
            }
        }
    }
    impl Decoder for Fake {
        type Error = ();
        fn sample_next_token(&self, _: &[f32]) -> u32 {
            self.draws
                .borrow_mut()
                .pop_front()
                .expect("excess target draw")
        }
        fn is_eos(&self, token: u32) -> bool {
            matches!(token, 99 | 248044 | 248046)
        }
        fn step_decode_auto(&mut self, token: u32, allow_bonus: bool) -> Result<Step, ()> {
            self.cache.push(token);
            if !allow_bonus {
                return Ok(Step::Serial(vec![]));
            }
            self.proposals += 1;
            self.cache.push(self.draft);
            let target = self.sample_next_token(&[]);
            let step = Step::verified(self.draft, target, self.is_eos(target), vec![]);
            if matches!(step, Step::Replay(_)) {
                self.cache.pop();
            } else {
                self.accepts += 1;
            }
            Ok(step)
        }
    }

    #[test]
    fn exact_histogram_including_termination() {
        for draft in [0, 1, 2, 99, 248044, 248046] {
            let mut counts = [0usize; 4];
            let mut hits = 0;
            for y in [0, 0, 0, 1, 1, 2, 99, 248044, 248046] {
                let mut m = Fake::new(&[7, y], draft);
                let out = generate(
                    &mut m,
                    vec![],
                    2,
                    Mode::Chat {
                        check_each_token: false,
                    },
                    |_| true,
                )
                .unwrap();
                counts[out.ids.get(1).copied().unwrap_or(3) as usize] += 1;
                assert_eq!(m.cache, out.ids);
                assert!(m.draws.borrow().is_empty());
                hits += m.accepts;
            }
            assert_eq!(counts, [3, 2, 1, 3]);
            assert_eq!(hits, if draft < 3 { 3 - draft as usize } else { 0 });
        }
    }

    #[test]
    fn every_short_path_matches_serial_for_chat_and_benchmark() {
        // Enumerate all 4-token target streams over two words and EOS.
        for code in 0..81 {
            let draws: Vec<_> = (0..4)
                .map(|j| [0, 1, 99][(code / 3usize.pow(j)) % 3])
                .collect();
            for limit in 0..=4 {
                for draft in [0, 1, 99] {
                    for benchmark in [false, true] {
                        let mut m = Fake::new(&draws, draft);
                        let mode = if benchmark {
                            Mode::Benchmark
                        } else {
                            Mode::Chat {
                                check_each_token: false,
                            }
                        };
                        let mut observed = vec![];
                        let out = generate(&mut m, vec![], limit, mode, |ids| {
                            observed = ids.to_vec();
                            true
                        })
                        .unwrap();
                        let want: Vec<_> = draws
                            .iter()
                            .copied()
                            .take(limit)
                            .take_while(|&x| x != 99)
                            .collect();
                        assert_eq!(out.ids, want);
                        assert_eq!(out.length_limited, want.len() == limit);
                        let consumed = (want.len() + 1).min(limit);
                        assert_eq!(m.draws.borrow().len(), draws.len() - consumed);
                        if !benchmark {
                            assert_eq!(observed, want);
                            assert_eq!(m.cache, want);
                            assert_eq!(out.passes + m.accepts, want.len());
                        } else {
                            assert!(want.starts_with(&m.cache));
                            assert!(want.len() - m.cache.len() <= 1);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn no_extra_commit_at_text_stop_or_tool_end() {
        let mut m = Fake::new(&[7, 5, 2], 5);
        let out = generate(
            &mut m,
            vec![],
            3,
            Mode::Chat {
                check_each_token: true,
            },
            |ids| ids.last() != Some(&5),
        )
        .unwrap();
        assert_eq!(out.ids, [7, 5]);
        assert!(!out.length_limited);
        assert_eq!(m.cache, out.ids);
        assert_eq!(m.proposals, 0);
        assert_eq!(m.draws.into_inner().len(), 1);
    }

    #[test]
    fn never_pair_across_eviction_boundary() {
        assert!(pair_fits(6, 2, 6));
        for held in [7, 8, 9, usize::MAX] {
            assert!(!pair_fits(held, 2, 6));
        }
    }

    #[test]
    fn stop_never_leaks_and_unfinished_prefix_flushes() {
        let stops = vec!["STOP".to_owned(), "结束".to_owned(), "".to_owned()];
        for (before, after, want) in [
            ("ABCST", "ABCSTOPx", "ABC"),
            ("ABC", "ABCSTOPx", "ABC"),
            ("起结", "起结束尾", "起"),
            ("AB<|im_", "AB<|im_end|>rest", "AB"),
        ] {
            assert_eq!(stream_prefix(before, &stops, false, false), want);
            let mut final_text = after.to_owned();
            assert!(trim_stop(&mut final_text, &stops));
            assert_eq!(stream_prefix(&final_text, &stops, false, true), want);
        }
        assert_eq!(stream_prefix("ABST", &stops, false, true), "ABST");
        assert_eq!(stream_prefix("ABSTz", &stops, false, false), "ABSTz");
        assert_eq!(stream_prefix("AB<tool_", &stops, true, false), "AB");
        assert_eq!(
            stream_prefix("AB<tool_call>payload", &stops, true, true),
            "AB"
        );
    }
}
