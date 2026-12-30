"""The fiesta bridge's photometry -> data-file conversion, focused on the
SNR >= 5 detection cut that keeps sub-threshold forced photometry (which still
carries a mag) out of the detection set."""

from pathlib import Path

import fiesta_bridge

HEADER = "mjd,filter,mag,magerr,flux,fluxerr,limiting_mag"


def _payload(tmp_path, rows):
    p = tmp_path / "phot.csv"
    p.write_text(HEADER + "\n" + "\n".join(rows) + "\n")
    return {"photometry": str(p)}


def test_subthreshold_forced_photometry_is_an_upper_limit_not_a_detection(tmp_path):
    payload = _payload(
        tmp_path,
        [
            "100.0,ztfg,19.0,0.05,1000,50,20.5",  # SNR 20 -> detection
            "100.0,ztfg,21.0,0.5,100,50,21.5",  # SNR 2  -> upper limit, same epoch
        ],
    )
    path, _min_mjd, _filters, n_det = fiesta_bridge._write_data_file(payload, tmp_path)
    assert n_det == 1
    assert fiesta_bridge.count_detections(payload) == 1
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
    assert sum(1 for ln in lines if not ln.endswith("inf")) == 1  # one real point
    assert any(ln.endswith("inf") for ln in lines)  # the sub-threshold one, censored


def test_snr_falls_back_to_magerr_when_flux_columns_absent(tmp_path):
    # Mag-only photometry (e.g. external spectrograph phot): SNR ~= 1.0857/magerr.
    payload = _payload(
        tmp_path,
        [
            "100.0,ztfr,19.0,0.05,,,20.5",  # SNR ~22 -> detection
            "101.0,ztfr,21.0,0.5,,,21.5",  # SNR ~2  -> not a detection
        ],
    )
    _path, _min_mjd, _filters, n_det = fiesta_bridge._write_data_file(payload, tmp_path)
    assert n_det == 1


def test_bright_forced_photometry_still_counts(tmp_path):
    # A high-SNR forced-photometry point is a real detection and must be kept.
    payload = _payload(tmp_path, ["100.0,ztfg,19.0,0.05,1000,20,20.5"])  # SNR 50
    assert fiesta_bridge.count_detections(payload) == 1


def test_dedupe_and_bin_dense_detections(tmp_path):
    # Duplicate alert + forced-phot at nearly identical MJD collapses to smaller magerr.
    payload = _payload(
        tmp_path,
        [
            "60000.5000,ztfg,19.1,0.10,830,80,20.5",
            "60000.5002,ztfg,19.0,0.05,910,45,20.5",
        ],
    )
    assert fiesta_bridge.count_detections(payload) == 1

    # >200 points get inverse-variance binned into 0.5 d per-filter bins.
    dense = [(60000.0 + 0.01 * i, "ztfg", 19.0, 0.1) for i in range(250)]
    binned = fiesta_bridge._bin_dense_detections(dense)
    assert len(binned) < 20


def test_fiesta_overlay_clips_unphysical_magnitudes():
    import numpy as np

    class FakeModel:
        def predict(self, x):
            return np.array([1.0, 10.0, 50.0]), {"ztfg": np.array([19.0, 22.0, 85.0])}

    curve = fiesta_bridge._fiesta_model_lightcurve(
        FakeModel(),
        {"tau_m": np.array([10.0, 12.0])},
        {"redshift": 0.0},
        ["ztfg"],
        trigger_time=60000.0,
        mag_max=28.0,
    )
    assert len(curve["ztfg"]) == 2
    assert all(p[1] <= 28.0 and p[3] <= 28.0 for p in curve["ztfg"])
