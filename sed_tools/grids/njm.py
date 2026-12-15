#!/usr/bin/env python3
"""NJMSpectraGrabber: spectral grids from the NJM mirror (data.nialljmiller.com), spectrum by spectrum.

It downloads every .txt spectrum plus flux_cube.bin, the .h5 bundle and lookup_table.csv, cut by Teff, logg,
[M/H] and wavelength if asked; the spectra then go through the cleaner. NJM's address and pause are in njm_mirror.
"""

import csv
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin

import numpy as np
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from ..njm_mirror import BASE_URL, NJM_CONNECT_TIMEOUT, USER_AGENT, inside, pause, paused, plain_reason, skip_ssl_verification
from .lookup import find_file_column, find_logg_column, find_metallicity_column, find_teff_column
from .spectrum_io import write_atomically

logger = logging.getLogger(__name__)

#: Connect and read timeouts of the availability check: a mirror that is down fails fast.
_TIMEOUT = (NJM_CONNECT_TIMEOUT, 10)


class NJMSpectraGrabber:
    """Grabber for data from NJM mirror server. Downloads ALL files including individual spectra.
    
    Supports optional axis cuts to filter which spectra are downloaded:
        teff_range:  (min, max) or None
        logg_range:  (min, max) or None
        meta_range:  (min, max) or None
        wl_range:    (min, max) or None  — applied post-download by trimming each spectrum
    """
    
    def __init__(self, base_dir: str = None, max_workers: int = 8):
        if base_dir is None:
            from ..cube.model import STELLAR_DIR_DEFAULT
            base_dir = str(STELLAR_DIR_DEFAULT)
        
        self.base_dir = base_dir
        self.max_workers = max_workers
        os.makedirs(base_dir, exist_ok=True)
        
        self.base_url = BASE_URL
        self.stellar_models_url = f"{self.base_url}/stellar_models"
        
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})
        
        # Cached index data (populated by _check_availability)
        self._index_data = None
        
        # NJM is not asked again while another client in this process found it down (already reported)
        self._available = not paused() and self._check_availability()
        
    def _check_availability(self) -> bool:
        """Whether the mirror answers a GET of index.json (cached for discover_models), failing fast.

        A failed certificate check is retried unverified, with a warning; an HTTP error status is
        confirmed by a HEAD of the base URL (below 500 means up); no answer at all means down, with
        nothing else tried. Plain HTTP is tried only when TLS fails with and without verification.
        """
        index_url = f"{self.base_url}/index.json"
        errors: List[str] = []
        for verify in (True, False):
            try:
                resp = self.session.get(index_url, timeout=_TIMEOUT, verify=verify)
            except requests.exceptions.SSLError as exc:
                errors.append(f"GET {index_url}: {exc}")
                continue  # try without certificate verification
            except requests.RequestException as exc:
                errors.append(f"GET {index_url}: {exc}")
                return self._unreachable(errors)
            if resp.status_code == 200:
                self._cache_index(resp)
            else:
                errors.append(f"GET {index_url}: HTTP {resp.status_code}")
                if not self._answers_head(verify, errors):
                    return self._unreachable(errors)
            if not verify:
                logger.warning("NJM mirror: certificate check failed (%s); continuing without certificate "
                               "verification", "; ".join(errors))
                skip_ssl_verification(self.session)
            return True
        return self._plain_http(index_url, errors)

    def _answers_head(self, verify: bool, errors: List[str]) -> bool:
        """Whether a HEAD of the base URL gets an answer below 500 (even a 403 means the server is up)."""
        try:
            resp = self.session.head(self.base_url, timeout=_TIMEOUT, verify=verify)
        except requests.RequestException as exc:
            errors.append(f"HEAD {self.base_url}: {exc}")
            return False
        if resp.status_code < 500:
            return True
        errors.append(f"HEAD {self.base_url}: HTTP {resp.status_code}")
        return False

    def _plain_http(self, index_url: str, errors: List[str]) -> bool:
        """Use plain HTTP when HTTPS cannot complete its TLS handshake at all."""
        http_index_url = index_url.replace("https://", "http://")
        try:
            resp = self.session.get(http_index_url, timeout=_TIMEOUT, verify=False)
        except requests.RequestException as exc:
            errors.append(f"GET {http_index_url}: {exc}")
            return self._unreachable(errors)
        if resp.status_code != 200:
            errors.append(f"GET {http_index_url}: HTTP {resp.status_code}")
            return self._unreachable(errors)
        self._cache_index(resp)
        self.base_url = self.base_url.replace("https://", "http://")
        self.stellar_models_url = self.stellar_models_url.replace("https://", "http://")
        skip_ssl_verification(self.session)
        logger.warning("NJM mirror: HTTPS failed (%s); using plain HTTP at %s", "; ".join(errors), self.base_url)
        return True

    @staticmethod
    def _unreachable(errors: List[str]) -> bool:
        """Report NJM down, and leave it alone in this whole process for a while (see njm_mirror.pause)."""
        reason = plain_reason(errors[-1].split(": ", 1)[-1])
        pause(reason, f"NJM mirror is unreachable ({reason}),\n  so its spectral grids are not offered", logger)
        return False

    def _cache_index(self, resp: requests.Response) -> None:
        """Keep index.json for discover_models; a body that is not JSON just isn't cached."""
        try:
            self._index_data = resp.json()
        except ValueError:
            pass  # server is alive; discover_models fetches the index again and reports why it fails

    def is_available(self) -> bool:
        """Return True if the mirror is available."""
        return self._available
    
    def discover_models(self) -> List[str]:
        """Discover available models from the mirror using cached index.

        Falls back to fetching index.json again, then to the directory listing.
        If the mirror is unreachable or none of these works, returns [] after
        a warning, so the other sources can still be offered.
        """
        if not self._available:
            return []  # _check_availability has already warned
        if self._index_data and self._index_data.get("models"):
            return _visible(self._index_data["models"])
        
        index_url = f"{self.base_url}/index.json"
        try:
            response = self.session.get(index_url, timeout=10)
            response.raise_for_status()
            data = response.json()
        except (requests.RequestException, ValueError) as exc:
            index_problem = str(exc)
        else:
            self._index_data = data
            if data.get("models"):
                return _visible(data["models"])
            index_problem = "it lists no models"

        try:
            models = _visible(self._parse_directory_listing(self.stellar_models_url))
            listing_problem = None if models else "it is empty"
        except requests.RequestException as exc:
            models, listing_problem = [], str(exc)
        if listing_problem:
            logger.warning("NJM mirror: neither the grid list %s (%s) nor the directory listing %s (%s) can be "
                           "read; NJM spectral grids are not offered",
                           index_url, index_problem, self.stellar_models_url, listing_problem)
        else:
            logger.warning("NJM mirror: could not read the grid list from %s (%s); using the directory listing "
                           "instead", index_url, index_problem)
        return models
            
    def _parse_directory_listing(self, url: str) -> List[str]:
        """The entries of the Apache directory listing at url; requests' error if it cannot be fetched."""
        response = self.session.get(url, timeout=15)
        response.raise_for_status()
    
        soup = BeautifulSoup(response.text, 'html.parser')
        
        items = []
        for link in soup.find_all('a'):
            item = link.get('href', '').rstrip('/')
            # Skip parent links, absolute links and the column-sorting links (?C=N;O=D)
            if not item or item.startswith(('..', '/', '?')):
                continue
            if item not in ['Name', 'Last modified', 'Size', 'Description']:
                items.append(item)

        return items
    
    def _model_dir(self, model_name: str) -> str:
        """The folder grid ``model_name`` is downloaded into; ValueError for a name that is not a folder's name there
        (njm_mirror.inside): it is a name from NJM's list of grids."""
        return str(inside(self.base_dir, model_name, f"NJM's list of grids ({self.base_url}/index.json)"))

    def _discover_model_files(self, model_name: str) -> Dict[str, List[str]]:
        """The grid folder's files by type, from its directory listing.

        Without a listing (e.g. a 403 from Apache's Options -Indexes) it warns and takes the spectra from
        lookup_table.csv and probes the auxiliary files; RuntimeError if lookup_table.csv cannot be read either.
        ValueError for a grid, or a listed spectrum or auxiliary file, that would not be saved in its own folder
        (njm_mirror.inside), before any is downloaded.
        """
        model_url = f"{self.stellar_models_url}/{model_name}/"
        model_dir = self._model_dir(model_name)
        
        result = {'txt_files': [], 'bin_files': [], 'h5_files': [], 'csv_files': [], 'other_files': []}
        
        try:
            all_files = self._parse_directory_listing(model_url)
            listing_problem = "it is empty"
        except requests.RequestException as exc:
            all_files = []
            listing_problem = str(exc)
        
        if all_files:
            for f in all_files:
                result[_category(f)].append(f)
                if _category(f) != 'other_files':  # the others are not downloaded
                    inside(model_dir, f, f"NJM's directory listing {model_url}")
            return result
        
        logger.warning("NJM mirror: no directory listing for %s (%s); taking spectrum names from lookup_table.csv",
                       model_url, listing_problem)
        result['txt_files'] = list(self._fetch_remote_lookup(model_name, model_url))
        for f in result['txt_files']:
            inside(model_dir, f, f"NJM's {urljoin(model_url, 'lookup_table.csv')}", nested=True)
        for aux_name, category in [("lookup_table.csv", 'csv_files'), ("variants_index.csv", 'csv_files'),
                                   (f"{model_name}.h5", 'h5_files'), ("flux_cube.bin", 'bin_files')]:
            if self.session.head(urljoin(model_url, aux_name), timeout=5).status_code == 200:
                result[category].append(aux_name)
        
        return result

    def get_model_metadata(self, model_name: str) -> Dict[str, any]:
        """Return metadata for a model, including list of all files.

        Raises RuntimeError if the mirror is unreachable or has no files for
        the model, and requests' error if a check for an auxiliary file gets
        no answer.
        """
        if not self._available:
            raise RuntimeError(f"NJM mirror {self.base_url} is unreachable; cannot fetch {model_name}")
        
        print(f"  Discovering files for {model_name} on NJM mirror...")
        
        # Never empty: without a listing, _fetch_remote_lookup raises when lookup_table.csv lists no spectra
        files = self._discover_model_files(model_name)

        print(f"    Found: {len(files['txt_files'])} spectra, {len(files['bin_files'])} .bin, "
              f"{len(files['h5_files'])} .h5, {len(files['csv_files'])} .csv")
        
        return {
            "provider": "njm-mirror",
            "model_name": model_name,
            "model_url": f"{self.stellar_models_url}/{model_name}/",
            **{key: files[key] for key in ('txt_files', 'bin_files', 'h5_files', 'csv_files')},
            "pre_processed": False,  # every spectrum goes through the cleaner
        }
    
    # ---- Axis cutting: the remote lookup table and the file list ----

    def _fetch_remote_lookup(self, model_name: str, model_url: str) -> Dict[str, Dict]:
        """The mirror's lookup_table.csv as {file name: {teff, logg, meta}}, NaN where a value is not a number.

        RuntimeError if the table cannot be fetched, has no file-name column, or lists no spectra.
        """
        lookup_url = urljoin(model_url, "lookup_table.csv")
        try:
            response = self.session.get(lookup_url, timeout=30)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"NJM mirror: could not fetch {lookup_url} for {model_name}: {exc}") from exc
        
        # The header row of SED_Tools lookup tables starts with '#'
        lines = response.text.splitlines()
        if not lines:
            raise RuntimeError(f"NJM mirror: {lookup_url} is empty")
        columns = [name.strip() for name in lines[0].lstrip('#').split(',')]
        reader = csv.DictReader(lines[1:], fieldnames=columns)
        file_col = find_file_column(columns)
        params = {'teff': find_teff_column(columns), 'logg': find_logg_column(columns),
                  'meta': find_metallicity_column(columns)}
        if not file_col:
            raise RuntimeError(f"NJM mirror: {lookup_url} has no recognizable filename column")
        
        result = {}
        for row in reader:
            fname = row.get(file_col, '').strip()
            if not fname:
                continue
            
            result[fname] = {key: _float_or_nan(row[col]) for key, col in params.items() if col}
        
        if not result:
            raise RuntimeError(f"NJM mirror: {lookup_url} lists no spectra")
        return result

    def _filter_files_by_params(self, txt_files: List[str], lookup: Dict[str, Dict],
                                teff_range: Optional[Tuple[float, float]] = None,
                                logg_range: Optional[Tuple[float, float]] = None,
                                meta_range: Optional[Tuple[float, float]] = None) -> List[str]:
        """The files whose lookup-table parameters lie in the ranges; files the table does not list are kept."""
        ranges = (('teff', teff_range), ('logg', logg_range), ('meta', meta_range))
        kept = []
        cut = unknown = 0
        for fname in txt_files:
            params = lookup.get(fname)
            if params is None:
                unknown += 1
            elif any(_outside(params, key, rng) for key, rng in ranges):
                cut += 1
                continue
            kept.append(fname)
        
        note = f" ({unknown} not in lookup — kept)" if unknown else ""
        print(f"  [njm] Axis cut: {len(kept)} kept, {cut} removed{note}")
        return kept

    def _apply_wavelength_cut(self, model_dir: str, txt_files: List[str],
                               wl_range: Tuple[float, float]) -> Tuple[int, List[str]]:
        """Trim the downloaded spectra in place to wl_range: (number trimmed, 'file: error' per failure).

        Files not on disk (failed downloads, which the caller reports) are skipped.
        """
        trimmed = 0
        failures = []
        
        for fname in txt_files:
            fpath = os.path.join(model_dir, fname)
            if not os.path.exists(fpath):
                continue
            try:
                if _trim_spectrum_file(fpath, wl_range):
                    trimmed += 1
            except OSError as exc:
                failures.append(f"{fname}: wavelength cut failed: {exc}")
            
        return trimmed, failures

    # ---- Grid info: parameter ranges before cutting ----

    def get_grid_info(self, model_name: str, model_url: Optional[str] = None) -> Optional[Dict]:
        """Fetch the lookup table and report available parameter ranges.
        
        Returns dict with keys: teff_min, teff_max, teff_unique (likewise for
        logg and meta) and n_spectra, or None (after a warning saying why)
        if the lookup table cannot be read.
        """
        if model_url is None:
            model_url = f"{self.stellar_models_url}/{model_name}/"
        
        try:
            lookup = self._fetch_remote_lookup(model_name, model_url)
        except RuntimeError as exc:
            logger.warning("No grid summary for %s: %s", model_name, exc)
            return None
        
        info = {'n_spectra': len(lookup)}
        for key in ('teff', 'logg', 'meta'):
            values = [p[key] for p in lookup.values() if key in p and np.isfinite(p[key])]
            if values:
                info[f'{key}_min'] = min(values)
                info[f'{key}_max'] = max(values)
                info[f'{key}_unique'] = len(set(values))
        return info
    
    # ---- Download ----

    def _download_one_file(self, url: str, output_path: str) -> None:
        """Download a single file. Raises on failure, leaving no partial or empty file."""
        def download(part):
            response = self.session.get(url, timeout=300, stream=True)
            response.raise_for_status()
            with open(part, 'wb') as f:
                for chunk in response.iter_content(chunk_size=65536):
                    f.write(chunk)
            if os.path.getsize(part) == 0:
                raise ValueError(f"{url} returned an empty file")
        write_atomically(output_path, download)

    def _fetch_file(self, model_dir: str, model_url: str, filename: str) -> Tuple[str, Optional[str]]:
        """Download one model file unless a complete copy is on disk: ('ok', 'skip' or 'fail', why it failed or None)."""
        output_path = os.path.join(model_dir, filename)

        # Written whole or not at all (write_atomically); a smaller file is a partial one an earlier version left
        if os.path.exists(output_path) and os.path.getsize(output_path) > (100 if filename.endswith('.csv') else 1024):
            return 'skip', None

        try:
            self._download_one_file(urljoin(model_url, filename), output_path)
        except (requests.RequestException, OSError, ValueError) as exc:
            return 'fail', f"{filename}: {exc}"
        return 'ok', None

    def _download_files(self, model_dir: str, model_url: str, txt_files: List[str],
                        aux_files: List[str]) -> Tuple[Dict[str, int], List[str]]:
        """Download the spectra in parallel, then the auxiliary files: (count per status, 'file: error' per failure)."""
        counts = {'ok': 0, 'skip': 0, 'fail': 0}
        failures: List[str] = []
        
        if txt_files:
            with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
                futures = [ex.submit(self._fetch_file, model_dir, model_url, f) for f in txt_files]
                for fut in tqdm(as_completed(futures), total=len(futures), desc="  Spectra"):
                    status, error = fut.result()
                    counts[status] += 1
                    if error:
                        failures.append(error)
        
        # The auxiliary files are rebuilt after cleaning anyway
        for filename in aux_files:
            status, error = self._fetch_file(model_dir, model_url, filename)
            counts[status] += 1
            print(f"    [{status}] {filename}")
            if error:
                failures.append(error)
        
        return counts, failures

    def _download_variants(self, model_dir: str, model_url: str, counts: Dict[str, int]) -> List[str]:
        """A split grid's variant folders as NJM serves them: each folder's flux_cube.bin and lookup_table.csv,
        and links to the grid's spectra its lookup table lists (as a local split makes them), so the grid needs no
        rebuild. Adds to ``counts``; returns the failures. ValueError for a variant folder that would not be in the
        grid's folder, before any variant is fetched, and for a spectrum name that would not be linked inside its
        variant's folder, before any is linked (njm_mirror.inside). An index refused so is renamed
        variants_index.csv.refused: left in place it would be kept by the next download (a complete file is not
        fetched again) and refused by every reading of the installed grids, so a rerun could not recover."""
        from ..cube.variants import _link_spectra, _variant_paths

        index = os.path.join(model_dir, "variants_index.csv")
        try:
            variants = _variant_paths(index)
        except ValueError:
            os.replace(index, index + ".refused")
            raise
        failures = []
        for rel in variants:
            subdir = os.path.join(model_dir, rel)
            os.makedirs(subdir, exist_ok=True)
            for name in ("lookup_table.csv", "flux_cube.bin"):
                status, error = self._fetch_file(subdir, urljoin(model_url, f"{rel}/"), name)
                counts[status] += 1
                print(f"    [{status}] {rel}/{name}")
                if error:
                    failures.append(f"{rel}/{error}")
            lookup = os.path.join(subdir, "lookup_table.csv")
            if os.path.isfile(lookup):
                with open(lookup, newline="", encoding="utf-8") as fh:
                    header = [c.strip().lstrip("#").strip() for c in fh.readline().split(",")]
                    column = header.index(find_file_column(header) or header[0])
                    _link_spectra(subdir, [row[column].strip() for row in csv.reader(fh) if row])
        return failures

    def _select_spectra(self, model_name: str, model_url: str, txt_files: List[str],
                        teff_range, logg_range, meta_range) -> List[str]:
        """Apply the parameter cuts to the spectrum list using the remote lookup table.

        RuntimeError if the table cannot be read, rather than downloading spectra outside the ranges.
        """
        print(f"  [njm] Applying parameter cuts...")
        for label, rng, fmt, unit in (("Teff: ", teff_range, ".0f", " K"), ("logg: ", logg_range, ".2f", ""),
                                      ("[M/H]:", meta_range, "+.2f", "")):
            if rng:
                print(f"    {label} {rng[0]:{fmt}} – {rng[1]:{fmt}}{unit}")

        lookup = self._fetch_remote_lookup(model_name, model_url)
        return self._filter_files_by_params(txt_files, lookup, teff_range=teff_range,
                                            logg_range=logg_range, meta_range=meta_range)
    
    def download_model_spectra(self, model_name: str, metadata: Dict[str, any],
                               teff_range: Optional[Tuple[float, float]] = None,
                               logg_range: Optional[Tuple[float, float]] = None,
                               meta_range: Optional[Tuple[float, float]] = None,
                               wl_range: Optional[Tuple[float, float]] = None) -> int:
        """Download files from the mirror for a model, with optional axis cuts.
        
        Parameters
        ----------
        model_name : str
            Name of the model to download.
        metadata : dict
            Metadata from get_model_metadata().
        teff_range : tuple of (min, max), optional
            Only download spectra with Teff in this range.
        logg_range : tuple of (min, max), optional
            Only download spectra with logg in this range.
        meta_range : tuple of (min, max), optional
            Only download spectra with [M/H] in this range.
        wl_range : tuple of (min, max), optional
            Trim downloaded spectra to this wavelength range (Angstroms)
            after download.
        
        Returns
        -------
        int
            Number of spectrum (.txt) files downloaded/available.

        Raises
        ------
        RuntimeError
            If the mirror is unreachable, the parameter cuts cannot be applied
            (lookup table unreadable), or any file could not be downloaded or
            trimmed. Every other file is still downloaded first, and the error
            lists each failure.
        """
        if not self._available:
            raise RuntimeError(f"NJM mirror {self.base_url} is unreachable; cannot download {model_name}")

        model_dir = self._model_dir(model_name)
        os.makedirs(model_dir, exist_ok=True)
        
        model_url = metadata.get("model_url", f"{self.stellar_models_url}/{model_name}/")
        
        txt_files, bin_files, h5_files, csv_files = (
            metadata.get(f"{kind}_files", []) for kind in ("txt", "bin", "h5", "csv"))
        
        has_param_cuts = any([teff_range, logg_range, meta_range])
        if has_param_cuts and txt_files:
            txt_files = self._select_spectra(model_name, model_url, txt_files,
                                             teff_range, logg_range, meta_range)
        
        if not (txt_files or bin_files or h5_files or csv_files):
            print(f"[njm] No files to download for {model_name}")
            return 0
        
        # When cutting by params or wavelength, skip downloading pre-built
        # .bin and .h5 since they contain the full grid and will be rebuilt
        # from the filtered .txt files anyway; with parameter cuts the lookup
        # table too, which lists spectra that are not downloaded
        if has_param_cuts or wl_range:
            skipped = [(bin_files, ".bin"), (h5_files, ".h5")] + ([(csv_files, ".csv")] if has_param_cuts else [])
            skipped_aux = [f"{len(files)} {suffix}" for files, suffix in skipped if files]
            if skipped_aux:
                print(f"  [njm] Skipping pre-built {', '.join(skipped_aux)} (will rebuild from filtered spectra)")
            bin_files = []
            h5_files = []
            if has_param_cuts:
                csv_files = []
        split = "variants_index.csv" in csv_files and not (has_param_cuts or wl_range)
        if split:  # its cubes are its variants' (below); its all-axes cube is built from them here, not downloaded
            from ..cube.fileio import ALL_AXES_NAME
            from ..cube.variants import ensure_all_axes_cube, write_all_axes_cube
            bin_files = [f for f in bin_files if f not in ("flux_cube.bin", ALL_AXES_NAME)]
        aux_files = bin_files + h5_files + csv_files
        
        print(f"[njm] Downloading {len(txt_files)} spectra + {len(aux_files)} auxiliary for {model_name}...")
        
        counts, failures = self._download_files(model_dir, model_url, txt_files, aux_files)
        if split and os.path.isfile(os.path.join(model_dir, "variants_index.csv")):
            fetched = counts["ok"]
            failures += self._download_variants(model_dir, model_url, counts)
            if not failures:  # rewritten only when a variant's files came new in this download
                (write_all_axes_cube if counts["ok"] > fetched else ensure_all_axes_cube)(model_dir)
        
        print(f"[njm] {model_name}: {counts['ok']} downloaded, {counts['skip']} skipped, {counts['fail']} failed")
        
        if wl_range and txt_files:
            print(f"  [njm] Applying wavelength cut (client-side): {wl_range[0]:.1f} – {wl_range[1]:.1f} Å")
            trimmed, trim_failures = self._apply_wavelength_cut(model_dir, txt_files, wl_range)
            failures.extend(trim_failures)
            if trimmed:
                print(f"  [njm] Trimmed wavelength range in {trimmed} files")
            else:
                print(f"  [njm] All spectra already within requested range")

        if failures:
            raise RuntimeError(f"NJM: {len(failures)} file(s) of {model_name} failed; the rest are in {model_dir}. "
                               f"Rerun to retry the failed files:\n  " + "\n  ".join(failures))
        # The number of spectra, as the other grabbers return; cleaning rebuilds the .h5, .bin and .csv
        return len(txt_files)


def _visible(names: List[str]) -> List[str]:
    """Drop hidden entries (names starting with '.')."""
    return [m for m in names if not m.startswith('.')]


def _category(name: str) -> str:
    """The _discover_model_files list a mirror file belongs in, by its suffix."""
    lower = name.lower()
    for suffix in ('.txt', '.bin', '.h5', '.csv'):
        if lower.endswith(suffix):
            return f"{suffix[1:]}_files"
    return 'other_files'


def _outside(params: Dict, key: str, rng: Optional[Tuple[float, float]]) -> bool:
    """Whether a range is given for key and params holds a known (finite) value outside it."""
    if not rng:
        return False
    value = params.get(key, float('nan'))
    return np.isfinite(value) and (value < rng[0] or value > rng[1])


def _float_or_nan(value) -> float:
    """A lookup-table cell as a float; NaN (an unknown parameter) if empty or not a number."""
    try:
        return float(value)
    except (ValueError, TypeError):  # TypeError: csv gives None for a short row
        return float('nan')


def _trim_spectrum_file(fpath: str, wl_range: Tuple[float, float]) -> bool:
    """Drop data rows outside wl_range, rewriting the file; True if anything was cut.

    Comment and blank lines are written first, then the kept data rows.
    Rows whose first field is not a number are kept.
    """
    wl_min, wl_max = wl_range
    header_lines = []
    data_lines = []
    n_data = 0

    with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith('#') or not stripped:
                header_lines.append(line)
                continue
            n_data += 1
            parts = stripped.split()
            try:
                keep = len(parts) < 2 or wl_min <= float(parts[0]) <= wl_max
            except ValueError:
                keep = True  # Keep unparseable lines
            if keep:
                data_lines.append(line)

    if len(data_lines) == n_data:
        return False
    with open(fpath, 'w', encoding='utf-8') as f:
        f.writelines(header_lines)
        f.writelines(data_lines)
    return True
