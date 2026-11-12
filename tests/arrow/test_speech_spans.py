"""Speech-span planning for a speech-regions transcription endpoint (moved from Chowder Cloud).

Source buffer limits must not become arbitrary speech cuts.
"""

import pytest
from chowder.arrow._producer.media_planned import (
    RATE,
    next_speech_span,
)
from chowder.arrow._producer.media_planned import (
    SPEECH_LOOKAHEAD_SAMPLES as LOOKAHEAD,
)
from chowder.arrow._producer.media_planned import (
    SPEECH_MAX_SAMPLES as MAX_SPEECH,
)
from chowder.arrow._producer.media_planned import (
    SPEECH_PADDING_SAMPLES as PADDING,
)


def region(start, end):
    return (round(start * RATE), round(end * RATE))


def test_leading_silence_does_not_spend_the_speech_duration_budget():
    # The former policy cut at 25 elapsed seconds, even when speech had only
    # just begun. A partial VAD endpoint is retained, not sent to Whisper.
    assert next_speech_span([region(22.736, 31)], LOOKAHEAD, False) == (0, 0, round(22.736 * RATE))
    # After retention/refill the completed phrase is submitted whole.
    assert next_speech_span([region(0, 5.6)], LOOKAHEAD, False) == (
        0,
        round(5.6 * RATE),
        round(5.6 * RATE),
    )


def test_completed_speech_groups_preserve_pauses_and_leave_unfinished_tail():
    assert next_speech_span([region(2, 8), region(11, 19), region(24, 31)], LOOKAHEAD, False) == (
        2 * RATE,
        19 * RATE,
        19 * RATE,
    )


def test_padding_and_upstream_maximum_split_are_not_replaced_by_a_midpoint():
    assert next_speech_span([region(0, 29.6), region(29.6, 31)], LOOKAHEAD, False) == (
        0,
        round(29.6 * RATE),
        round(29.6 * RATE),
    )


def test_silence_retains_padding_and_eof_flushes_it():
    assert next_speech_span([], LOOKAHEAD, False) == (0, 0, LOOKAHEAD - PADDING)
    assert next_speech_span([], PADDING, True) == (0, 0, PADDING)


def test_eof_is_the_only_time_an_input_edge_finalizes_short_speech():
    assert next_speech_span([region(0, 3)], 3 * RATE, True) == (0, 3 * RATE, 3 * RATE)
    assert next_speech_span([region(0, 30), region(30, 31)], LOOKAHEAD, True) == (
        0,
        MAX_SPEECH,
        MAX_SPEECH,
    )


@pytest.mark.parametrize(
    "regions,size,eof",
    [
        ([region(0, 31)], LOOKAHEAD, False),
        ([region(0, 31)], LOOKAHEAD, True),
        ([region(0, 5), region(4, 8)], LOOKAHEAD, False),
        ([(True, 10)], LOOKAHEAD, False),
        ([region(0, 2)], 2 * RATE, False),
        ([], LOOKAHEAD + 1, False),
    ],
)
def test_invalid_vad_contract_never_silently_becomes_a_hard_cut(regions, size, eof):
    with pytest.raises(ValueError):
        next_speech_span(regions, size, eof)


def test_shared_cursor_retains_speech_crossing_input_edge_without_overlap():
    import numpy as np
    from chowder.arrow._producer.media_planned import planned_audio_chunks

    audio = np.zeros(90 * RATE, dtype="<f4")
    audio[29 * RATE : 35 * RATE] = 0.1

    def plan(samples, eof):
        # Deterministic padded-region fixture, not a second VAD implementation.
        voiced = np.flatnonzero(samples)
        regions = (
            [
                (
                    max(0, int(voiced[0]) - PADDING),
                    min(len(samples), int(voiced[-1]) + 1 + PADDING),
                )
            ]
            if len(voiced)
            else []
        )
        return next_speech_span(regions, len(samples), eof)

    values = list(
        planned_audio_chunks(
            (audio[i : i + RATE] for i in range(0, len(audio), RATE)),
            plan,
            buffer_samples=LOOKAHEAD,
        )
    )
    speech = [value for value in values if len(value[3])]
    assert len(speech) == 1
    assert speech[0][2] == pytest.approx(28.6)
    np.testing.assert_array_equal(speech[0][3], audio[29 * RATE - PADDING : 35 * RATE + PADDING])
    assert values[-1][1] == 90


def test_shared_cursor_yields_early_speech_before_reading_long_silent_tail():
    import numpy as np
    from chowder.arrow._producer.media_planned import planned_audio_chunks

    read = 0

    def blocks():
        nonlocal read
        for second in range(900):
            read += 1
            yield np.full(RATE, 0.1 if 1 <= second < 4 else 0, dtype="<f4")

    def plan(samples, eof):
        assert not eof
        assert len(samples) == LOOKAHEAD
        return next_speech_span([region(0.6, 4.4)], len(samples), eof)

    iterator = planned_audio_chunks(blocks(), plan, buffer_samples=LOOKAHEAD)
    try:
        first = next(iterator)
        assert first[2] == pytest.approx(0.6)
        assert len(first[3]) == round(3.8 * RATE)
        assert read <= 32
    finally:
        iterator.close()
    assert read <= 32
