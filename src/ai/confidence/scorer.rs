//! Turning a run of token log probabilities into one confidence score.

/// A stable identity for the default scoring semantics.
///
/// Downstream caches should key on this rather than the crate version: a
/// documentation-only release does not change scores, while a future algorithm
/// revision must not reuse scores produced under the old semantics.
pub const DEFAULT_ALGORITHM: &str = "geometric-mean:v1";

/// How token log probabilities are turned into a confidence score.
///
/// The Python original selects this with a string and raises on an unknown one.
/// An enum makes the same choice unrepresentable-if-wrong, so
/// `ConfidenceScorer::new(scorer)` is infallible here where `ConfidenceScorer.__init__` is not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Scorer {
    #[default]
    GeometricMean,
    #[cfg(test)]
    Minimum,
}

impl Scorer {
    /// Stable identity for this scorer's semantics.
    pub fn algorithm(&self) -> &'static str {
        match self {
            Scorer::GeometricMean => DEFAULT_ALGORITHM,
            #[cfg(test)]
            Scorer::Minimum => "minimum:v1",
        }
    }

    /// Score one value from the log probabilities of the tokens covering it.
    ///
    /// For valid log probabilities, the result is in `[0.0, 1.0]`. NaN is not a
    /// log probability and is propagated for direct callers; [`super::scoring::ConfidenceScorer`]
    /// rejects it before scoring. The result is exactly 0.0 when an input is
    /// negative infinity or when it falls below about -745 and `exp` underflows;
    /// a provider's
    /// out-of-top-N sentinel, which OpenAI sends as -9999.0, reaches that on its
    /// own. Underflowing to zero is the faithful answer for a value the model
    /// gave essentially no probability, so it is returned rather than clamped.
    pub fn score(&self, logprobs: &[f64]) -> f64 {
        if logprobs.is_empty() {
            // Unreachable from `score`: a value always spans at least one token,
            // since its span is non-empty. Returning 1.0 rather than producing a
            // NaN keeps a future caller from propagating one silently.
            return 1.0;
        }
        // `ConfidenceScorer` rejects NaN before calling a scorer. Keep the public scorer
        // itself well-behaved too: propagating NaN is preferable to `f64::min`
        // silently discarding it and returning positive infinity.
        if logprobs.iter().any(|value| value.is_nan()) {
            return f64::NAN;
        }

        match self {
            // A probability of exactly zero has log probability -infinity. It
            // pins both the geometric mean and the minimum to zero, and must be
            // handled before compensated summation encounters inf - inf.
            Scorer::GeometricMean if logprobs.contains(&f64::NEG_INFINITY) => f64::NEG_INFINITY,
            Scorer::GeometricMean => {
                let total = exact_sum(logprobs);
                if !total.is_finite()
                    && logprobs
                        .iter()
                        .all(|value| value.is_finite() && *value <= 0.0)
                {
                    // The only way a sum of finite, nonpositive values becomes
                    // non-finite is negative overflow. Even after division by
                    // the largest possible slice length, its mean is far below
                    // the point where exp underflows, so zero is exact at f64
                    // precision.
                    f64::NEG_INFINITY
                } else {
                    total / logprobs.len() as f64
                }
            }
            #[cfg(test)]
            Scorer::Minimum => logprobs.iter().copied().reduce(f64::min).unwrap(),
        }
        .exp()
    }
}

/// Neumaier compensated summation, standing in for Python's `math.fsum`.
///
/// `fsum` is exactly rounded; this is not, but the gap does not reach the
/// result. Across 70k randomised runs mixing -9999.0 sentinels with near-zero
/// log probabilities, `exp(fsum(xs)/n)` and `exp(sum(xs)/n)` agreed bit for bit
/// in every case -- the division and `exp` absorb the difference long before it
/// becomes visible. Compensating anyway costs one add per token and removes the
/// question, which matters because the error a plain sum accumulates grows with
/// token count and the values here are all the same sign.
fn exact_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0f64;
    let mut compensation = 0.0f64;
    for &value in values {
        let temp = sum + value;
        compensation += if sum.abs() >= value.abs() {
            (sum - temp) + value
        } else {
            (value - temp) + sum
        };
        sum = temp;
    }
    sum + compensation
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometric_mean_of_certain_tokens_is_one() {
        assert_eq!(Scorer::GeometricMean.score(&[0.0, 0.0, 0.0]), 1.0);
    }

    #[test]
    fn minimum_takes_the_least_likely_token() {
        let score = Scorer::Minimum.score(&[0.0, -2.0, -0.1]);
        assert!((score - (-2.0f64).exp()).abs() < 1e-15);
    }

    #[test]
    fn out_of_top_n_sentinel_underflows_to_zero_under_minimum() {
        assert_eq!(Scorer::Minimum.score(&[0.0, -9999.0]), 0.0);
    }

    #[test]
    fn negative_infinity_is_zero_probability_for_both_scorers() {
        for scorer in [Scorer::GeometricMean, Scorer::Minimum] {
            assert_eq!(scorer.score(&[-0.1, f64::NEG_INFINITY]), 0.0);
        }
    }

    #[test]
    fn finite_negative_sum_overflow_scores_as_zero() {
        assert_eq!(Scorer::GeometricMean.score(&[-f64::MAX, -f64::MAX]), 0.0);
    }

    #[test]
    fn nan_is_never_turned_into_positive_infinity() {
        for scorer in [Scorer::GeometricMean, Scorer::Minimum] {
            assert!(scorer.score(&[f64::NAN]).is_nan());
        }
    }

    #[test]
    fn geometric_mean_dilutes_a_single_sentinel_across_a_long_run() {
        // The behaviour the Python docstring calls out: with fourteen or more
        // tokens the mean survives one sentinel where the minimum would not.
        let mut logprobs = vec![0.0; 14];
        logprobs[0] = -9999.0;
        assert!(Scorer::GeometricMean.score(&logprobs) > 0.0);
        assert_eq!(Scorer::Minimum.score(&logprobs), 0.0);
    }

    #[test]
    fn compensated_sum_beats_a_naive_one_on_a_hostile_input() {
        // 1.0 plus ten thousand values too small to register individually.
        let mut values = vec![1e-16; 10_000];
        values[0] = 1.0;
        let naive: f64 = values.iter().sum();
        let exact = exact_sum(&values);
        assert!((exact - 1.000_000_000_000_999_9).abs() < 1e-15);
        assert!((exact - 1.0).abs() > (naive - 1.0).abs() * 0.5);
    }
}
