# Machine learning

SED_Tools has two small neural networks for spectra. A model is trained once
on a grid and then loaded by name whenever it is needed.

- The ‘completer’ extends spectra with limited wavelength coverage (e.g.
  the far ultraviolet to 1.3 µm) to shorter and longer wavelengths.
- The ‘generator’ makes a whole spectrum from Teff, log g and [M/H] alone.

Both need the `full` extra, which adds torch and scikit-learn (see
[Install](install.md)). They train on a grid with a 3-axis `flux_cube.bin`,
which for a split grid means one variant folder. Trained models are saved
under `~/.sed_tools/data/stellar_models/models/`.

![Completer predictions against the true spectra](prediction_examples.png)

## The completer

The completer is trained on a grid with complete wavelength coverage. Each
training example is a random window cut from one of the grid's spectra, and
the network learns to predict the whole spectrum (as normalised log flux) from
that window. The loss counts only valid points outside the window, so grids
with different wavelength sampling can be used. When a spectrum is extended,
the prediction fades into a blackbody at the star's Teff over about half a
decade in wavelength beyond the end of the data.

When it extends a spectrum, the network reads the input only between 796 and
12,563 Å, and it was trained on spectra that fill that whole window. An input
that leaves part of the window empty (an optical spectrum from 3,000 to
10,000 Å, or one that stops at 1 µm) gives unreliable results: the added flux
can be wrong by orders of magnitude.

Even for an input that fills the window, the added flux is an estimate.
Trained on Kurucz2003all and tested on stars left out of training, the J, H
and Ks magnitudes of extended spectra were off by a median of 0.36 mag with
the default 100 epochs, 0.61 mag with 50 and 0.32 mag with 200. The worst
single star was off by 2.3, 3.4 and 1.8 mag. A larger training grid (2,845
spectra) brought the median to 0.14 mag and the worst star to 0.51 mag.
Compare extended spectra with a known spectrum of the same kind before
relying on them.

To try it, download the part of Kurucz2003all from 700 Å to 1.3 µm, which
covers the whole window, into another folder. Then train the completer on
the full-range variant and extend the short one:

```bash
sed-tools grids --source njm --grids Kurucz2003all --teff 5000 6000 --logg 4 5 \
  --wavelength 700 13000 --base ~/short_grids
```

```python
from pathlib import Path
from sed_tools.api import SED

completer = SED.ml_completer()
completer.train(grid="Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s",
                epochs=200, save_name="kurucz_completer")

short = Path.home() / "short_grids/Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s"
extended = completer.extend(str(short), wavelength_range=(500, 50000),
                            output=str(Path.home() / "short_grids/Kurucz_extended"))
print(len(extended), extended[0].wavelength.min(), extended[0].wavelength.max())

completer = SED.ml_completer().load("kurucz_completer")     # a saved model, later
```

`train(grid, epochs=100, batch_size=32, save_name=None)` and
`extend(catalog, wavelength_range=None, output=None)` take grid names under
`~/.sed_tools/data/stellar_models/`, or absolute paths as above. `extend`
writes the extended spectra and a lookup table to `output` (default
`<catalog>_extended`) and returns them as a `SpectralGrid`. Spectra that
already cover the range are copied unchanged. The input grid's lookup table
needs Teff, log g and [M/H] columns.

`sed-tools ml_completer` (menu entry 8) does the same in a terminal. It
trains, lists the trained models and extends a grid.

Both ML menus (`ml_completer`, and `ml_generator` without `--auto`) keep
their models where the Python API does: in `models` in the grid folder, which
is `~/.sed_tools/data/stellar_models/models/` unless `--base` names another
grid folder. `--models-dir DIR` names another folder. SED_Tools 0.6.0 and
earlier kept the menus' models in `./models`, in the folder the command was
run in. Those models are not moved: when `./models` holds trained models, a
menu prints a line pointing them out, and `--models-dir models` uses them.
The menus ask questions that no option answers, so without a terminal they
stop with exit status 2.
The message then names the Python calls on this page (`SED.ml_completer()`
with `train`, `load` and `extend`; `SED.ml_generator()` with `train`, `load`,
`generate` and `generate_with_outputs`; `MLGenerator.list_models()`) and the
interactive menu (`sed-tools` with no command). Those calls and
`ml_generator --auto` run unattended.

## The generator

The generator is trained on a flux cube and learns the whole spectrum from
Teff, log g and [M/H] alone. Log scaling and normalisation handle the flux's
dynamic range. `generate_with_outputs` also writes diagnostic plots of the
parameter-space coverage.

```python
from sed_tools.api import SED, MLGenerator

generator = SED.ml_generator()
generator.train(grid="Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s",
                save_name="sed_generator_Kurucz2003all", epochs=50)

wl, flux = generator.generate(teff=5777, logg=4.44, metallicity=0.0)
wl, flux = generator.generate_with_outputs(teff=5777, logg=4.44, metallicity=0.0,
                                           output_dir="sun_sed")       # .txt and two PNGs

generator = SED.ml_generator().load("sed_generator_Kurucz2003all")
print(generator.parameter_ranges())
print([m["name"] for m in MLGenerator.list_models()])
```

`train(grid, epochs=200, batch_size=64, save_name=None, max_samples=10000)`
saves the model as `models/<save_name>` (default `sed_generator_<grid>`).
Training leaves out any spectrum whose flux is negative or non-finite
anywhere and reports how many were left out. A zero is kept as a real value
but left out of the fit, because log flux cannot hold it.

`parameter_ranges()` gives the range actually trained on. Since spectra can
be left out, this can be narrower than the grid's. For this Kurucz cut it is
the whole 4000–8000 K. `generate` warns about parameters outside the
training ranges, and `check_bounds=False` turns the warning off.

![Generator diagnostic: parameter coverage](sed_T6969_g4.20_m+0.02_params.png)

![Generator diagnostic: spectrum](sed_T6969_g4.20_m+0.02_spectrum.png)

From the command line, `sed-tools ml_generator` (menu entry 9) trains,
generates and lists models. `--auto` runs a hyperparameter search with optuna
and then trains the best model. It needs the `ml-tune` extra as well as
`full`:

```bash
sed-tools ml_generator --auto \
  --library ~/.sed_tools/data/stellar_models/Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s \
  --output ~/.sed_tools/data/stellar_models/models/auto --trials 5 --epochs 20
```

`--trials` (default 20) sets the number of search trials and `--epochs`
(default 100) the longest final training. Given as 0, each takes its default
and the command prints `using defaults: 20 trials, 100 epochs`. Without
`--output` the generator is saved where the menu saves one, in
`sed_generator_<library folder>` under the models folder
(`~/.sed_tools/data/stellar_models/models/`, or `--models-dir`). The command
prints the folder it saved to.

A trained generator can also fill Teff gaps in a flux cube, with `sed-tools
densify --ml-model ~/.sed_tools/data/stellar_models/models/sed_generator_Kurucz2003all`
(see [Spectral grids](grids.md)).

## Saving generated spectra

`generate` returns two arrays, which can be written with numpy:

```python
from pathlib import Path
import numpy as np
from sed_tools.api import SED

generator = SED.ml_generator().load("sed_generator_Kurucz2003all")
out = Path("generated")
out.mkdir(exist_ok=True)
stars = [
    {"name": "Sun",      "teff": 5777, "logg": 4.44, "met": 0.0},
    {"name": "HD_cool",  "teff": 4500, "logg": 4.60, "met": -0.5},
]
for star in stars:
    wl, flux = generator.generate(teff=star["teff"], logg=star["logg"], metallicity=star["met"])
    np.savetxt(out / f"{star['name']}.txt", np.column_stack([wl, flux]))
```
