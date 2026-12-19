"""LocalAgreement-2: which words of a growing hypothesis are safe to show.

Each partial decode transcribes the whole segment so far, so its last words are guesses that
the next decode may change. A word is confirmed once two consecutive decodes agree on it at
the same position. Confirmed words are never taken back.

The method is LocalAgreement-n with n = 2, from Macháček, Dabre and Bojar, "Turning Whisper
into Real-Time Transcription System" (2023).
"""

import re

_PUNCTUATION = re.compile(r"[^\w]+", re.UNICODE)


def _key(word: str) -> str:
    """Two spellings of one word agree if they differ only in case or punctuation."""
    return _PUNCTUATION.sub("", word).casefold()


class LocalAgreement:
    """Feed it each new hypothesis for one segment; read back what is confirmed."""

    def __init__(self) -> None:
        self._confirmed: list[str] = []
        self._previous: list[str] = []
        self._tentative: list[str] = []

    @property
    def confirmed_text(self) -> str:
        return " ".join(self._confirmed)

    @property
    def tentative_text(self) -> str:
        """The latest hypothesis beyond the confirmed words."""
        return " ".join(self._tentative)

    def update(self, hypothesis: str) -> bool:
        """Take the newest hypothesis. True if more words are now confirmed."""
        words = hypothesis.split()
        done = len(self._confirmed)
        agreed = 0
        for new, old in zip(words[done:], self._previous[done:], strict=False):
            if _key(new) != _key(old) or not _key(new):
                break
            agreed += 1
        # The newest decode's spelling and punctuation are used for the words just confirmed.
        self._confirmed.extend(words[done : done + agreed])
        self._previous = words
        self._tentative = words[len(self._confirmed) :]
        return agreed > 0
