# Machine learning

Two neural networks for spectral energy distributions (SEDs), trained once on
a grid and loaded by name:

- the ‘completer’ extends spectra with limited wavelength coverage;
- the ‘generator’ makes a spectrum from Teff, log g and [M/H].

Both need the `full` extra ([Install](install.md)) and a grid with a 3-axis
`flux_cube.bin` (one variant of a split grid), named under the grid directory
or by absolute path.

![Completer predictions against the true spectra](prediction_examples.png)

## The completer

```text
SED.ml_completer(model_root=None, models_dir="models") -> MLCompleter
MLCompleter.train(grid, epochs=100, batch_size=32, save_name=None)
MLCompleter.load(model_name)
MLCompleter.extend(catalog, wavelength_range=None, output=None) -> SpectralGrid
```

- Training needs a grid with complete wavelength coverage.
- `extend` writes the extended spectra and a lookup table (Teff, log g and
  [M/H] columns needed) to `output` (default `<catalog>_extended`); spectra
  already covering `wavelength_range` are copied. Beyond the data the
  prediction fades into a Teff blackbody.
- The network reads only 796–12,563 Å. An input that does not fill this
  window gives unreliable flux.
- Measured accuracy (Kurucz2003all, stars left out of training, J, H and Ks
  of extended spectra): median error 0.36 mag at the default 100 epochs, 0.61
  at 50 and 0.32 at 200; worst star 2.3, 3.4 and 1.8 mag. A 2,845-spectrum
  training grid gave a median of 0.14 mag and a worst star of 0.51 mag.

## The generator

```text
SED.ml_generator(model_root=None, models_dir="models") -> MLGenerator
MLGenerator.train(grid, epochs=200, batch_size=64, save_name=None, max_samples=10000)
MLGenerator.load(model_name)
MLGenerator.generate(teff, logg, metallicity, check_bounds=True) -> (wavelength, flux)
MLGenerator.generate_with_outputs(teff, logg, metallicity, output_dir=None, check_bounds=True) -> (wavelength, flux)
MLGenerator.parameter_ranges() -> dict
MLGenerator.list_models(models_dir="models") -> list of dicts (with "name")
```

- `train` saves `models/<save_name>` (default `sed_generator_<grid>`),
  leaving out spectra with negative or non-finite flux.
- `parameter_ranges()` is the range trained on; `generate` warns outside it
  unless `check_bounds=False`.
- `generate_with_outputs` also writes the spectrum (`.txt`) and two
  diagnostic plots to `output_dir`.

![Generator diagnostic: parameter coverage](sed_T6969_g4.20_m+0.02_params.png)

![Generator diagnostic: spectrum](sed_T6969_g4.20_m+0.02_spectrum.png)

## The menus

```text
sed-tools ml_completer [--base DIR] [--models-dir DIR]
sed-tools ml_generator [--base DIR] [--models-dir DIR] [--auto --library PATH [--output DIR] [--trials N] [--epochs N]]
```

- Models are kept in `models/` in the grid folder (`--base`), or in
  `--models-dir`. Models in `./models` from SED_Tools 0.6.0 and earlier are
  used with `--models-dir models`.
- Without a terminal the menus exit 2, naming the Python calls that do their
  tasks: `SED.ml_completer()` with `train`, `load` and `extend`;
  `SED.ml_generator()` with `train`, `load`, `generate` and
  `generate_with_outputs`; `MLGenerator.list_models()`.
- `ml_generator --auto --library PATH` (a grid folder) searches
  hyperparameters with optuna (the `ml-tune` extra), then trains the best
  model: `--trials` (default 20), `--epochs` (default 100). Without
  `--output` it saves `sed_generator_<library folder>` in the models folder.
  Python:
  `sed_tools.ml.tuning.AutoTrainer().train_best(library, output, n_trials=20, epochs=100)`.
