

def test_broken_shared_library_is_not_reported_as_not_installed():
    """A package that IS installed but cannot load needs a different message.

    From the control PC: opencv-python installed fine and then failed on
    libgthread-2.0.so.0, and the message told the operator to run the pip
    command they had just run. The distinction is the whole value of the
    message, so it is pinned.
    """
    from nimbus._optional import MissingAnalysisDependency, missing

    exc = missing(
        "Particle finding",
        ImportError("libgthread-2.0.so.0: cannot open shared object file"),
        extra="analysis",
    )
    text = str(exc)
    assert "system" in text
    assert "not installed" not in text
    assert "pip install" not in text
    # The class must not regress: callers catch the specific one.
    assert isinstance(exc, MissingAnalysisDependency)


def test_genuinely_absent_package_still_says_how_to_install_it():
    from nimbus._optional import missing

    text = str(missing("Particle finding", ImportError("No module named 'cv2'"),
                       extra="analysis"))
    assert "not installed" in text
    assert "pip install" in text


def test_opencv_dependency_is_the_headless_build():
    """nimbus never opens a window, and the GUI build needs libraries a
    locked-down instrument PC does not have."""
    import pathlib
    import re

    text = pathlib.Path(__file__).parent.parent.joinpath("pyproject.toml").read_text()
    opencv = re.findall(r'"(opencv[^"]*)"', text)
    assert opencv, "no opencv dependency found"
    for spec in opencv:
        assert "headless" in spec, f"{spec} is the GUI build"
