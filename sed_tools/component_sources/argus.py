"""Argus Array: ``Argus/DR280`` (current hardware) and ``Argus/System`` (legacy).

Argus/DR280
    The survey bands ``beta`` (Chroma CT446-162bp) and ``rho`` (Chroma
    CT699-259bp) on PlaneWave DeltaRho 280 (DR280) telescopes with Sony
    IMX461 sensors.  Each factor is a separate component, and filter
    variants select alternative filter curves:

    ``filter``  ``production`` (default): the mean of the measured Chroma
                production-lot curves (order SO448371), each averaged over
                the DR280 beam.  ``design``: argus_sim's
                ``argus_beta_ct446.csv`` and ``argus_rho_ct699.csv``, the
                vendor design curves averaged over the DR280 beam.
                ``addem``: the ADDem demonstrator, which flew the same CT446
                beta filter (design curve) and the earlier CT692-276bp red
                filter (``rho0``); its rho is synthref's beam-averaged rho0
                curve.
    ``optics``  the DR280 vendor-coating model ``dr280_vendor_s2s2`` (hdps
                ``addem_optics.csv``), which ADDem and production share.
    ``qe``      ``imx455_qe.csv``.  The IMX455 stands in for the deployed
                IMX461, for which no QE curve is available.

    The published ``beta.dat`` and ``rho.dat`` are the default filter x
    optics x qe, composed from the component files by :func:`compose_band`,
    so composing the defaults reproduces them exactly.  No atmosphere.

    Only the design filters and the QE are public (argus-hdps/argus_sim,
    MIT); they are downloaded at a pinned commit.  The optics curve, the
    rho0 curve and the lot curves are not public: they are read from ``raw``, and without them
    the build stops and says to install Argus/DR280 from the NJM mirror,
    which serves them.

Argus/System
    Nill's beta and rho curves of 30 September 2026, which MESA_ARGUS,
    argus_star and custom_colors read: ArgusSim's ``argus_g.csv`` (beta) or
    ``bandpass_560_825nm.csv`` (an idealised rho box) x
    ``optics_throughput.csv`` (a PlaneWave CDK model) x ``imx455_qe.csv``.
    This builder adds their components from those four files in ``raw`` and
    writes SED_Tools metadata on the curves' column row (line 1, which
    released MESA discards); their samples are never touched.  Three inputs
    are public at argus_sim commit 785c92e8; ``optics_throughput.csv`` is
    only in the private ArgusSim repository.  All four are archived on NJM
    (``source_evidence/filters/2026-10-27-argus``).

Both instruments are labelled energy-counting (``DetectorType=energy``,
``DetectorTypeSource=user``): the Argus team states that the Argus sensors
are energy counting (N. Miller, 2026-10-27), although argus_sim's
throughput.py describes the product as a photon-rate response.  A ``user``
type is never replaced by an SVO resolution, and products composed from the
components keep it.

Every input is pinned by SHA-256, and a different file stops the build.
A filter curve listed in :data:`MEANS` is the plain mean of its inputs on
their common grid, rounded to 1e-7.
"""

from __future__ import annotations

import hashlib
import io
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple, Union

import numpy as np

from ..filters.combine import write_filter_index
from ..filters.compose import (FILTER, OPTICS, QE, SHARED, InstrumentManifest, add_component,
                                 compose_band)
from ..filters.curve_metadata import ENERGY, read_filter_header, write_filter_file, write_filter_header
from ._common import register_variant
from ._original import CachingSession, Curve

FACILITY = "Argus"
BANDS = ("beta", "rho")

ARGUS_SIM_REPO = "https://github.com/argus-hdps/argus_sim"
ARGUS_SIM_COMMIT = "37a25ebbdc4f5151d5845e1cb1ccfc4c1abf7b85"
ARGUS_SIM_SYSTEM_COMMIT = "785c92e8e423055e933d19f934054ca76ebd20e3"
ARGUS_SIM_RAW = ("https://raw.githubusercontent.com/argus-hdps/argus_sim/{commit}"
                 "/src/argus_sim/data/throughputs/{file}")
NJM_HINT = ("Install the curves and components from the NJM mirror instead "
            "(sed_tools.Filters.fetch('Argus', '{instrument}')), or pass raw= (--raw) a directory "
            "holding these files.")


@dataclass(frozen=True)
class Input:
    """A tabulated input in nm, pinned by SHA-256.

    It is downloaded from ``url`` when one is given, and otherwise read from
    the ``raw`` directory as ``file``.  ``origin`` says where it comes from.
    """

    file: str
    sha256: str
    origin: str
    url: Optional[str] = None
    skip: int = 1        # header lines
    column: int = 1      # transmission column (column 0 is the wavelength)
    percent: bool = False

    @property
    def source(self) -> str:
        return self.url or self.origin


def _argus_sim(file: str, sha256: str, commit: str = ARGUS_SIM_COMMIT, **kw) -> Input:
    url = ARGUS_SIM_RAW.format(commit=commit, file=file)
    return Input(file, sha256, f"argus-hdps/argus_sim @{commit[:8]} (public, MIT)", url=url, **kw)


HDPS = "argus-hdps/hdps (private, BSD-3-Clause)"
ARGUSSIM = "argus-hdps/ArgusSim (private)"
SYNTHREF = "argus-hdps/synthref (removed from GitHub; no licence file)"

CDK_ORIGIN = (f"{ARGUSSIM} src/argus_sim/data/throughputs/optics_throughput.csv @d3255b74; byte-identical "
              f"to {HDPS} Argus_optics_throughput.csv on unmerged branches")

#: Argus/DR280 inputs by component file stem.
DR280_INPUTS: Dict[str, Input] = {
    "beta_ct446": _argus_sim("argus_beta_ct446.csv",
                             "415924a517adbbf4e392f485d0c9b2ae4d89004ff6f1b37f0358b0bb1464d879"),
    "rho_ct699": _argus_sim("argus_rho_ct699.csv",
                            "e4d2e035f8f87a824a203a07756e058699877962807c7be2412c7815228a328f"),
    "imx455": _argus_sim("imx455_qe.csv", "69970a4e9dbab1b42a9f9a27f01e30cc49cc724ce6c0a9613c5d1f55015b1838",
                         skip=0),
    "rho0_ct692": Input(
        "synthref_response_rho.csv", "0e3fe5043012b74a6071063d77bf6fa6023e42eee7be489b7a290478e67fbbef",
        f"{SYNTHREF} passbands/synthref_response_rho.csv @9b29bc7f, column filter_beam", column=2),
    "dr280": Input(
        "addem_optics.csv", "2a0b646ee16a9d2a856af3dfedcdecde3e0c613a0bcf94f35775d3b0964de739",
        f"{HDPS} packages/hdps_orchestrate/src/hdps/orchestrate/data/throughput/addem_optics.csv @8745a72c, "
        "on unmerged branches feat/photocal-gaia-xp and feature/gaia-xp-pipeline; numerically identical to "
        "the optics column of synthref's passbands"),
}

#: Chroma production lots of order SO448371, each averaged over the DR280 beam (synthref export_lot_curves.py):
#: band -> (part, {lot: SHA-256 of passbands/lots_SO448371/<band>_<part>_lot<lot>_DR280beam.csv, column T}).
SO448371_LOTS: Dict[str, Tuple[str, Dict[str, str]]] = {
    "beta": ("CT446-162bp", {
        "454784": "80f82bb2ba3eab67a8eb0094c337b2260e13c98c1c82dde487909ca79d938954",
        "454817": "9cfd22a672f5a61bafe39800cfac54fad5365a923da225b43c651b85b0f32a49",
        "454914": "7919e7734b0483835d03d33125e80c0ad58cb1f65734357973fe009ed566b073",
        "454945": "54b37c9bb61861e1c85ab59a73f36a63779a213ed103aada0c011c8aa8d7bccc",
        "454950": "595b0b9777570b3dc35966035f5ba4089677b58e71857ff905169b4dc6bef0c3",
        "455111": "034890467d366cc375932861576f3bb3f01eeb48e6cecd1fc8f8d8b926b57cf0",
        "455132": "6acfd00cc24f1d8c7e76e9ef27abd9af8fa02873ced243e3b7008d0a5a4996f0",
        "455157": "f7a0f15f00090a639dd46c3bb4db31d8a7cc876d5ebcb398217ccda87baf93d1"}),
    "rho": ("CT699-259bp", {
        "454930": "2f74407f16073c2b33150ca01d9e9a5170e277f73b964e2355f6f1a23395e145",
        "454931": "68f96378dc830f0e3c4603f1c624776978c8c5152638c5a5a0bc7d1f3426c028",
        "454983": "74a149ec99754d0c56d87dbbbc3ddebc10c5a5decf886e8b3dc74923f7bbd537",
        "455077": "6231f6dcdf381fbe68e88bdbdda00a8c80d6f9d08bbd07cba25e2b50975c05de",
        "455124": "3692b285e11827abedade174fb7df773e5f5bbbd3525c0eb45cbf483fc3ca809",
        "455126": "6e2487b6f0c41325021ba28395c2f066fa94750a98103e78ea416ff1ec4c11f4",
        "455127": "3e3ecb1f1673abc0fd7b329bd6c8e90323aa3c4504e13dba1a8d2f044714eb36",
        "455150": "21192dff14a5eaa24926c3ff40ab529f840462fd5f119993b188bf25766235d0",
        "455162": "bd82cd6c5046714936bce8fa01f565e21220ddc9fc86f64c915b051dd6de59c8",
        "455166": "836d735f0bd27ab38fc63181d332a17b4058d38b3045339b26f9b0a3bc217caf",
        "455176": "3b5d222dc3abd83d80a038aa11cfbad9899e9852cb223326e39f5aa0be39669f",
        "455184": "9f92cdfef7a226597ce3a63508613c4f0e849d97f54347cd05983446ab599976",
        "455197": "b6496bbe0eb4aab55aec94a677d410d061e54315522d80bba78947e2fe23c517",
        "455212": "bce7f97803c3e6fb5df56679d482e0e759a24ef02e5401fee7be60d54b9d60e5"}),
}
DR280_INPUTS.update({
    f"{band}_lot{lot}": Input(f"{band}_{part}_lot{lot}_DR280beam.csv", sha256,
                              f"{SYNTHREF} passbands/lots_SO448371/{band}_{part}_lot{lot}_DR280beam.csv @2c22a49, "
                              "column T")
    for band, (part, lots) in SO448371_LOTS.items() for lot, sha256 in lots.items()})

#: component curve -> (the DR280_INPUTS it is the mean of, source)
MEANS: Dict[str, Tuple[Tuple[str, ...], str]] = {
    f"{band}_so448371_mean": (
        tuple(f"{band}_lot{lot}" for lot in lots),
        f"Chroma production lot measurements (Argus team), {part}, order SO448371: mean of {len(lots)} lots, each "
        f"averaged over the DR280 beam ({SYNTHREF} passbands/lots_SO448371/{band}_{part}_lot*_DR280beam.csv "
        "@2c22a49, column T); derived by NJM, 2026-10-30")
    for band, (part, lots) in SO448371_LOTS.items()}

#: filter variant -> (band -> DR280_INPUTS or MEANS key, description)
FILTER_VARIANTS: Dict[str, Tuple[Dict[str, str], str]] = {
    "production": ({"beta": "beta_so448371_mean", "rho": "rho_so448371_mean"},
                   "Production filters as measured: the mean of the Chroma production lot measurements (Argus team; "
                   "order SO448371, 8 CT446-162bp and 14 CT699-259bp lots), each averaged over the DR280 beam "
                   "(synthref export_lot_curves.py)"),
    "design": ({"beta": "beta_ct446", "rho": "rho_ct699"},
               "Production filters as designed: Chroma CT446-162bp and CT699-259bp design curves averaged over the "
               "DR280 beam (argus_sim argus_beta_ct446.csv, argus_rho_ct699.csv)"),
    "addem": ({"beta": "beta_ct446", "rho": "rho0_ct692"},
              "ADDem demonstrator: the CT446-162bp design beta curve and the CT692-276bp red filter rho0 in the rho "
              "band (synthref's beam-averaged rho0 curve)"),
}
DEFAULT_FILTER = "production"
OPTICS_KEY = "dr280"  # the only DR280 optics: ADDem and production share it

#: Nill's decision for both instruments (2026-10-27).  ``user`` is outside
#: the SVO precedence order, so an SVO resolution never replaces it, and
#: composed products keep it (filters.compose._band_detector_type).
DETECTOR_TYPE, DETECTOR_SOURCE = ENERGY, "user"
DETECTOR_NOTE = (
    "user: the Argus team states that the Argus sensors are energy counting (N. Miller, 2026-10-27). "
    "This overrides argus_sim's throughput.py, which gives the IMX455 QE in electrons per photon "
    "(qe_freq = ... * (u.electron / u.photon)) and calls the product a 'photon-rate response'; synthref's "
    "passbands README also says 'Per-star rate ∝ ∫ F_λ · λ · R dλ (photon counting)'."
)

DR280_NOTES = (
    "Argus Array survey bands beta (Chroma CT446-162bp) and rho (Chroma CT699-259bp) on PlaneWave DeltaRho 280 "
    "(DR280) telescopes with Sony IMX461 sensors. The published curves are filter x optics x qe with the default "
    "filter variant ('production'), composed by SED_Tools from the component files (linear interpolation on the "
    "merged grid; zero outside a component's tabulated range), so composing the defaults reproduces them exactly. "
    "Filter variants: 'production' (default): the mean of the Chroma production lot measurements (Argus team; "
    "order SO448371, 8 CT446-162bp beta lots and 14 CT699-259bp rho lots), each Chroma's normal-incidence "
    "measurement averaged over the DR280 beam by synthref's export_lot_curves.py (column T of "
    "passbands/lots_SO448371/*_DR280beam.csv, synthref @2c22a49); the mean is derived by NJM (arithmetic mean on "
    "the vendor's 0.5 nm grid, rounded to 1e-7). Individual telescopes differ from the mean by up to about 7 mmag "
    "in beta (lots 454945, 454950 and 455111 have red edges 2 nm bluer) and 2 mmag in rho, except rho lot 455077 "
    "(red edge sags to about 55% from 818 nm; about +4 mmag at BP-RP 1 and +10 to +13 mmag/mag). 'design': "
    "argus_sim's argus_beta_ct446.csv and argus_rho_ct699.csv (commit 37a25ebb), Chroma's design curves averaged "
    "over the DR280 beam; every measured lot is 1.4-4.2 nm bluer at the beta red edge and 1-6 nm bluer at the rho "
    "red edge than these. Caveat: argus_rho_ct699.csv (2026-09-25) may use synthref's earlier single-field-angle "
    "beam model rather than the field average used for argus_beta_ct446.csv (2026-10-21). 'addem': the ADDem "
    "(Argus Deep-field Demonstrator) filters: the CT446-162bp design beta curve and the earlier CT692-276bp red "
    "filter rho0 in the rho band, from the filter_beam column of synthref's synthref_response_rho.csv (synthref's "
    "README calls it 'rho0 CT692-276 theory, AOI n_eff 1.6', its code defaults the measured lot 452749; "
    "unresolved). ADDem's own calibration curves (synthref, hdps) used a beta curve with a provisional +5 nm red "
    "edge; that curve is archive-only. "
    "Optics: the DR280 vendor-coating model dr280_vendor_s2s2, which ADDem and production share (two "
    "'supplier 2' enhanced-aluminium mirrors digitised by eye from the vendor coating sheet, three CDGM corrector "
    "lenses, six AR surfaces at 0.5%; no window, since the filter substrate is in the filter curve and the "
    "sensor cover glass in the QE). It is a model; no measured optics exist. "
    "QE: Sony IMX455, digitised from the datasheet (version and figure not recorded). The deployed sensor is "
    "the IMX461; no IMX461 QE curve is available, so the IMX455 stands in, as in every Argus pipeline. "
    "DetectorType energy (user): the Argus team states that the Argus sensors are energy counting (N. Miller, "
    "2026-10-27); argus_sim's throughput.py describes the product as a photon-rate response. "
    "No atmosphere is published or offered: the only one in the Argus repositories "
    "(pachon_modtran_atm_aerosols.txt) is LSST's Cerro Pachon MODTRAN model at airmass 1.2 "
    "(syseng_throughputs siteProperties/pachonModtranAtm_12_aerosol.dat), labelled airmass 1.0, and not the "
    "Argus site. "
    "Not public: the optics curve (hdps unmerged branches), the rho0 curve and the lot curves (synthref, removed "
    "from GitHub); NJM is their source. "
    "Archive-only, available on request: the legacy design-study bands (r, i, A, r+i, i+z, r+i+z and the "
    "560-825 nm rho box) and the provisional red-edge beta curve. Nill's earlier curves, which his MESA projects "
    "use, are Argus/System; their PlaneWave CDK optics curve is Argus/System's optics component."
)

#: Argus/System inputs, read from ``raw``: role or band -> input.
SYSTEM_INPUTS: Dict[str, Input] = {
    "beta": Input("argus_g.csv", "17b780b86c231c1c0084ce22d2d4b77b383d55f44733a5d361af1078e94b0d6c",
                  f"{ARGUSSIM} @d3255b74; public at {ARGUS_SIM_REPO} @{ARGUS_SIM_SYSTEM_COMMIT[:8]} "
                  "(Chroma CT446-162bp collimated design curve, percent)", percent=True),
    "rho": Input("bandpass_560_825nm.csv", "f0b82e3c445c62d90738987af3743915621ff92dfe6aa9d496b206497d781ce6",
                 f"{ARGUSSIM} @0e4716a2; public at {ARGUS_SIM_REPO} @{ARGUS_SIM_SYSTEM_COMMIT[:8]} "
                 "(idealised 560-825 nm box, not the real rho filter)"),
    OPTICS: Input("optics_throughput.csv", "8cf704337544e227c7f4c5fdb8add77f44c064af233bca2d4659ce6b6af727e9",
                  CDK_ORIGIN + " (PlaneWave CDK model, not the DR280)"),
    QE: Input("imx455_qe.csv", "69970a4e9dbab1b42a9f9a27f01e30cc49cc724ce6c0a9613c5d1f55015b1838",
              f"{ARGUSSIM} @d3255b74; public at {ARGUS_SIM_REPO} @{ARGUS_SIM_SYSTEM_COMMIT[:8]} "
              "(Sony IMX455 QE, digitised)", skip=0),
}

SYSTEM_NOTES = (
    "Legacy: Nill's Argus beta and rho curves of 30 September 2026, which MESA_ARGUS, argus_star and "
    "custom_colors read. Their samples are served unchanged; only the column row (line 1, which released MESA "
    "discards) carries SED_Tools metadata, so MESA reads the same numbers. beta = argus_g.csv (Chroma "
    "CT446-162bp collimated design curve) and rho = bandpass_560_825nm.csv (an idealised 560-825 nm box, not the "
    "real rho filter), each x optics_throughput.csv (a PlaneWave CDK model, not the DR280) x imx455_qe.csv. "
    "DetectorType energy (user): the Argus team states that the Argus sensors are energy counting (N. Miller, "
    "2026-10-27); argus_sim's throughput.py describes the product as a photon-rate response. "
    "Published curves are ArgusSim's system response (PCHIP filters/optics, "
    "CubicSpline QE extrapolated to 300 nm). Composed products use linear "
    "interpolation and do not extrapolate the QE: filter x optics x qe differs from the published curves "
    "near the steep filter edges (by up to 0.072 in beta at 527.8 nm and 0.026 in rho at 561.7 nm; in-band rms "
    "0.0034 and 0.0015), and the pivot wavelengths agree within 0.4 A. The current hardware is Argus/DR280."
)


# --------------------------------------------------------------------- Inputs
def _parse(data: bytes, spec: Input) -> Curve:
    """(Angstrom, fraction) from a comma-separated table in nm (its bytes already match the pin)."""
    table = np.loadtxt(io.StringIO(data.decode("utf-8")), delimiter=",", skiprows=spec.skip,
                       usecols=(0, spec.column), ndmin=2)
    return table[:, 0] * 10.0, (table[:, 1] / 100.0 if spec.percent else table[:, 1])


def _read_inputs(inputs: Mapping[str, Input], raw: Optional[Path], instrument: str,
                 fetch: Optional[CachingSession] = None) -> Dict[str, Curve]:
    """Every input as (Angstrom, fraction), SHA-256 checked; the local (non-public) ones before any download."""
    missing = [spec for spec in inputs.values()
               if spec.url is None and (raw is None or not (raw / spec.file).is_file())]
    if missing:
        listing = "; ".join(f"{spec.file} ({spec.origin})" for spec in missing)
        where = f"in {raw}" if raw is not None else "(no raw directory given)"
        raise FileNotFoundError(
            f"{FACILITY}/{instrument} needs files that are not public, and they are missing {where}: "
            f"{listing}. " + NJM_HINT.format(instrument=instrument))
    curves = {}
    for key, spec in inputs.items():
        data = fetch.get(spec.url).content if spec.url else (raw / spec.file).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != spec.sha256:
            raise ValueError(f"{spec.source}: SHA-256 {digest} is not the pinned {spec.sha256}; "
                             f"this is not the file {FACILITY}/{instrument} is built from")
        curves[key] = _parse(data, spec)
    return curves


def _with_means(curves: Mapping[str, Curve]) -> Dict[str, Curve]:
    """``curves`` plus every :data:`MEANS` curve: the plain mean of its inputs, rounded to 1e-7.

    The pinned inputs of one mean share one wavelength grid.
    """
    out = dict(curves)
    for key, (parts, _) in MEANS.items():
        out[key] = curves[parts[0]][0], np.round(np.mean([curves[p][1] for p in parts], axis=0), 7)
    return out


def _source(key: str) -> str:
    if key == "imx455":
        return f"{DR280_INPUTS[key].source} (Sony IMX455, digitised; stands in for the deployed IMX461)"
    return MEANS[key][1] if key in MEANS else DR280_INPUTS[key].source


# ---------------------------------------------------------------- Argus/DR280
def _label_detector(manifest: InstrumentManifest) -> None:
    """Record the Argus team's detector convention (both instruments) in ``manifest``."""
    manifest.detector_type = DETECTOR_TYPE
    manifest.detector_types = {band: DETECTOR_TYPE for band in BANDS}
    manifest.detector_type_sources = {band: DETECTOR_SOURCE for band in BANDS}
    manifest.sources["detector_type"] = DETECTOR_NOTE


def _add_dr280_components(inst_dir: Path, manifest: InstrumentManifest, curves: Mapping[str, Curve]) -> None:
    """Write every component file and register the defaults and the filter variants."""
    filter_files = {}
    for band, key in FILTER_VARIANTS[DEFAULT_FILTER][0].items():
        filter_files[key] = add_component(inst_dir, FILTER, *curves[key], band=band, name=key,
                                          source=_source(key), manifest=manifest)
    for bands, _ in FILTER_VARIANTS.values():
        for band, key in bands.items():
            if key not in filter_files:  # a variant's own curve, not a default component
                filter_files[key] = add_component(inst_dir, FILTER, *curves[key], band=band, name=key,
                                                  source=_source(key))
    for name, (bands, description) in FILTER_VARIANTS.items():
        info = {"default": True} if name == DEFAULT_FILTER else {}
        if all(k in MEANS for k in bands.values()):  # derived curves list their inputs
            info.update(derived=True, lots={b: [{"file": f"passbands/lots_SO448371/{DR280_INPUTS[p].file}",
                                                 "sha256": DR280_INPUTS[p].sha256} for p in MEANS[k][0]]
                                            for b, k in bands.items()})
        register_variant(manifest, FILTER, name, {b: filter_files[k] for b, k in bands.items()},
                         description=description, sources={b: _source(k) for b, k in bands.items()}, **info)
    add_component(inst_dir, OPTICS, *curves[OPTICS_KEY], band=SHARED, name=OPTICS_KEY,
                  source=DR280_INPUTS[OPTICS_KEY].source, manifest=manifest)
    add_component(inst_dir, QE, *curves["imx455"], band=SHARED, name="imx455", manifest=manifest,
                  source=_source("imx455"))


def _write_dr280(inst_dir: Path, curves: Mapping[str, Curve]) -> None:
    """Write the components, the published totals of the defaults, the MESA index and the manifest."""
    manifest = InstrumentManifest(facility=FACILITY, instrument="DR280", bands=list(BANDS), ground_based=True)
    _label_detector(manifest)
    _add_dr280_components(inst_dir, manifest, curves)
    for band, filter_key in FILTER_VARIANTS[DEFAULT_FILTER][0].items():
        total = compose_band(inst_dir, band, (FILTER, OPTICS, QE), manifest=manifest)
        sources = " | ".join(_source(k) for k in (filter_key, OPTICS_KEY, "imx455"))
        write_filter_file(inst_dir / f"{band}.dat", total.wavelength, total.transmission,
                          detector_type=DETECTOR_TYPE, source=DETECTOR_SOURCE, filter_id=f"{FACILITY}/DR280.{band}",
                          wavelength_unit="Angstrom",
                          extra={"Components": "filter+optics+qe", "ComponentsSource": "composed",
                                 "Sources": sources})
    write_filter_index(inst_dir, "DR280")

    manifest.published = {"components": "filter+optics+qe", "source": "composed"}
    manifest.published_bands = {band: "filter+optics+qe" for band in BANDS}
    manifest.sources["argus_sim"] = (f"{ARGUS_SIM_REPO}/tree/{ARGUS_SIM_COMMIT} (MIT, Copyright (c) 2026 "
                                     "The University of North Carolina at Chapel Hill)")
    manifest.sources["synthref"] = (f"{SYNTHREF} @2c22a4954326f4ba9c8373c8d9c49dc89a0ff869 (2026-10-16, Hank Corbett): "
                                    "passbands/lots_SO448371 (Chroma production lot measurements (Argus team), order "
                                    "SO448371, averaged over the DR280 beam) and passbands/synthref_response_rho.csv")
    manifest.notes = DR280_NOTES
    manifest.save(inst_dir)


def build_dr280(filter_root: Union[str, Path], raw: Union[str, Path, None] = None, *,
                session=None, archive_dir: Union[str, Path, None] = None) -> Path:
    """Write Argus/DR280: components, variants, published totals, MESA index and manifest.

    Everything is built in a temporary directory first.  A published curve
    or MESA index already installed is never replaced: if it differs from
    the new build, nothing is written and this raises.  ``archive_dir``
    keeps every download with its URL, retrieval time (UTC) and SHA-256.
    """
    raw = Path(raw) if raw else None
    curves = _with_means(_read_inputs(DR280_INPUTS, raw, "DR280", CachingSession(session, archive_dir)))
    inst_dir = Path(filter_root) / FACILITY / "DR280"
    with tempfile.TemporaryDirectory(prefix="argus-dr280-") as tmp:
        staged = Path(tmp) / "DR280"
        staged.mkdir()
        _write_dr280(staged, curves)
        for name in [f"{band}.dat" for band in BANDS] + ["DR280"]:
            installed = inst_dir / name
            if installed.exists() and installed.read_bytes() != (staged / name).read_bytes():
                raise RuntimeError(f"{installed} differs from a fresh build of its components and is never "
                                   "replaced; nothing was written. Build into an empty directory to compare.")
        shutil.copytree(staged, inst_dir, dirs_exist_ok=True)
    return inst_dir


# ------------------------------------------------------ Argus/System (legacy)
def system_header(band: str) -> Dict[str, str]:
    """The column-row metadata of the legacy ``Argus/System`` curve of ``band``.

    ``ComponentsSource=original``: the curves are the Argus team's own,
    stored as published.
    """
    return {"FilterID": f"{FACILITY}/System.{band}", "DetectorType": DETECTOR_TYPE,
            "DetectorTypeSource": DETECTOR_SOURCE, "WavelengthUnit": "Angstrom",
            "Components": "filter+optics+qe", "ComponentsSource": "original",
            "Sources": " | ".join(SYSTEM_INPUTS[key].source for key in (band, OPTICS, QE))}


def build_system(filter_root: Union[str, Path], raw: Union[str, Path, None] = None) -> Path:
    """Add the components of the legacy Argus/System curves and label the curves' column row.

    Only line 1 of each published curve changes (:func:`system_header`);
    its samples are kept byte for byte.  It reads local files only, so it takes no ``session`` or ``archive_dir``.
    """
    filter_root = Path(filter_root)
    instrument_dir = filter_root / FACILITY / "System"
    raw = Path(raw) if raw else filter_root / FACILITY / "raw"
    curves = _read_inputs(SYSTEM_INPUTS, raw, "System")
    instrument_dir.mkdir(parents=True, exist_ok=True)
    for band in BANDS:
        published = instrument_dir / f"{band}.dat"
        if published.is_file() and not write_filter_header(
                published, {**read_filter_header(published), **system_header(band)}):
            raise ValueError(f"{published} has no column row (line 1) to hold its metadata")

    manifest = InstrumentManifest.load(instrument_dir)
    manifest.facility, manifest.instrument = FACILITY, "System"
    manifest.bands = list(BANDS)
    manifest.published = {"components": "filter+optics+qe", "source": "Argus ArgusSim system response"}
    manifest.published_bands = {band: "filter+optics+qe" for band in BANDS}
    _label_detector(manifest)
    manifest.ground_based = True
    manifest.components = {}

    for band in BANDS:
        add_component(instrument_dir, FILTER, *curves[band], band=band,
                      source=SYSTEM_INPUTS[band].source, manifest=manifest)
    add_component(instrument_dir, OPTICS, *curves[OPTICS], band=SHARED, name="optics",
                  source=SYSTEM_INPUTS[OPTICS].source, manifest=manifest)
    add_component(instrument_dir, QE, *curves[QE], band=SHARED, name="imx455",
                  source=SYSTEM_INPUTS[QE].source, manifest=manifest)

    manifest.notes = SYSTEM_NOTES
    manifest.save(instrument_dir)
    return instrument_dir


def build(filter_root: Union[str, Path], raw: Union[str, Path, None] = None, *, instrument: str = "System",
          **options) -> Path:
    """Build ``Argus/<instrument>`` (``DR280`` or ``System``); see the module docstring.

    ``options`` (``session``, ``archive_dir``) go to :func:`build_dr280`; :func:`build_system` takes none.
    """
    return {"DR280": build_dr280, "System": build_system}[instrument](filter_root, raw, **options)
