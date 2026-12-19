from whisper_streaming_no_vad.agreement import LocalAgreement


def test_a_word_is_confirmed_only_when_two_decodes_in_a_row_agree_on_it() -> None:
    agreement = LocalAgreement()
    assert not agreement.update("no focal")
    assert (agreement.confirmed_text, agreement.tentative_text) == ("", "no focal")

    assert agreement.update("no focal lesion")
    assert (agreement.confirmed_text, agreement.tentative_text) == ("no focal", "lesion")

    assert agreement.update("no focal lesion in the")
    assert agreement.confirmed_text == "no focal lesion"


def test_a_confirmed_word_is_never_taken_back() -> None:
    agreement = LocalAgreement()
    agreement.update("the liver is normal")
    agreement.update("the liver is normal in size")
    assert agreement.confirmed_text == "the liver is normal"

    # The model changes its mind about early words. What was shown stays shown, and the
    # words after it are still confirmed, because two decodes in a row agree on them.
    assert agreement.update("a river is normal in size")
    assert agreement.confirmed_text == "the liver is normal in size"
    assert agreement.tentative_text == ""


def test_a_word_the_model_keeps_changing_is_not_confirmed_until_it_settles() -> None:
    agreement = LocalAgreement()
    for hypothesis in ("cyst mesh", "cyst measures", "cyst measured twelve"):
        agreement.update(hypothesis)
    assert agreement.confirmed_text == "cyst"
    agreement.update("cyst measured twelve millimetres")
    assert agreement.confirmed_text == "cyst measured twelve"


def test_case_and_punctuation_do_not_stop_two_decodes_agreeing() -> None:
    agreement = LocalAgreement()
    agreement.update("no free fluid")
    assert agreement.update("No free fluid. The")
    # The newest decode's spelling is the one shown.
    assert agreement.confirmed_text == "No free fluid."


def test_an_empty_or_shorter_hypothesis_changes_nothing() -> None:
    agreement = LocalAgreement()
    agreement.update("simple cyst")
    agreement.update("simple cyst in")
    assert not agreement.update("")
    assert not agreement.update("simple")
    assert agreement.confirmed_text == "simple cyst"
