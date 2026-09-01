

def _red_mask(path):
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(path))
    return (a[:, :, 0] > 150) & (a[:, :, 1] < 110) & (a[:, :, 2] < 110)


def test_points_px_marks_every_measured_place(tmp_path):
    """The survey must say WHERE the spectra came from.

    A particle loop takes one spectrum per particle; without markers the
    preview records the area but not the places, which is the question an
    operator actually has a month later.
    """
    import numpy as np

    from nimbus.nxem.preview import write_preview

    pts = [(76, 293), (181, 418), (230, 287)]
    out = write_preview(
        np.zeros((512, 512)), tmp_path / "s.png", points_px=pts
    )
    red = _red_mask(out)

    for row, col in pts:
        assert red[row - 20:row + 20, col - 20:col + 20].sum() > 20, (
            f"no marker near {(row, col)}"
        )
        # The ring centre stays clear: a filled marker hides the very
        # particle it points at.
        assert not red[row - 1:row + 2, col - 1:col + 2].any()

    # Nothing invented where nothing was measured.
    assert red[380:460, 30:120].sum() == 0


def test_marker_labels_scale_with_the_image():
    """A fixed-size font is illegible on a large survey, and an index nobody
    can read cannot be matched to its spectrum."""
    import numpy as np
    import tempfile
    from pathlib import Path

    from nimbus.nxem.preview import write_preview

    sizes = {}
    for n in (512, 2048):
        with tempfile.TemporaryDirectory() as d:
            out = write_preview(
                np.zeros((n, n)), Path(d) / "s.png", points_px=[(n // 2, n // 2)]
            )
            sizes[n] = int(_red_mask(out).sum())

    assert sizes[2048] > sizes[512] * 4, (
        f"markers did not scale with the image: {sizes}"
    )


def test_points_px_is_optional_and_changes_nothing_when_absent(tmp_path):
    import numpy as np

    from nimbus.nxem.preview import write_preview

    img = np.zeros((256, 256))
    a = write_preview(img, tmp_path / "a.png")
    b = write_preview(img, tmp_path / "b.png", points_px=None)
    assert a.read_bytes() == b.read_bytes()
