# Machine learning

Two small neural networks for spectral energy distributions (SEDs), each
trained once on a grid and then loaded by name:

- the ‘completer’ extends spectra with limited wavelength coverage (e.g. the
  far ultraviolet to 1.3 µm) to shorter and longer wavelengths;
- the ‘generator’ makes a whole spectrum from Teff, log g and [M/H] alone.

Both need the `full` extra (torch and scikit-learn; [Install](install.md)) and
train on a grid with a 3-axis `flux_cube.bin`, i.e. one variant folder of a
split grid. Grid names are taken under `~/.sed_tools/data/stellar_models/`,
or as absolute paths. The notebook
[07_ml_generation_and_completion](https://github.com/nialljmiller/SED_Tools/blob/main/jupyter_notebooks/07_ml_generation_and_completion.ipynb)
runs both.

![Completer predictions against the true spectra](prediction_examples.png)

## The completer

```text
SED.ml_completer(model_root=None, models_dir="models") -> MLCompleter
MLCompleter.train(grid, epochs=100, batch_size=32, save_name=None)
MLCompleter.load(model_name)
MLCompleter.extend(catalog, wavelength_range=None, output=None) -> SpectralGrid
```

- Training needs a grid with complete wavelength coverage. Each example is a
  random window cut from one of its spectra, and the network learns the whole
  spectrum (as normalised log flux) from the window. The loss counts only
  valid points outside the window, so grids with different wavelength
  sampling can be used.
- `extend` writes the extended spectra and a lookup table to `output`
  (default `<catalog>_extended`) and returns them. Spectra that already cover
  `wavelength_range` are copied unchanged. The input's lookup table needs
  Teff, log g and [M/H] columns. Beyond the end of the data the prediction
  fades into a blackbody at the star's Teff over about half a decade in
  wavelength.
- The network reads the input only between 796 and 12,563 Å and was trained
  on spectra that fill that window. An input that leaves part of it empty (an
  optical spectrum from 3,000 to 10,000 Å, or one that stops at 1 µm) gives
  unreliable results: the added flux can be wrong by orders of magnitude.
- Measured accuracy, for inputs that fill the window: trained on Kurucz2003all
  and tested on stars left out of training, the J, H and Ks magnitudes of
  extended spectra were off by a median of 0.36 mag with the default 100
  epochs, 0.61 mag with 50 and 0.32 mag with 200; the worst single star by
  2.3, 3.4 and 1.8 mag. A larger training grid (2,845 spectra) brought the
  median to 0.14 mag and the worst star to 0.51 mag. The added flux is an
  estimate, to be checked against a known spectrum of the same kind.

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

- It learns the whole spectrum from Teff, log g and [M/H] on a flux cube, with
  log scaling and normalisation for the flux's dynamic range.
- `train` saves the model as `models/<save_name>` (default
  `sed_generator_<grid>`). It leaves out any spectrum whose flux is negative or
  non-finite anywhere and reports how many; a zero is kept as a value but left
  out of the fit, as log flux cannot hold it.
- `parameter_ranges()` gives the range actually trained on, which can be
  narrower than the grid's. `generate` warns about parameters outside it;
  `check_bounds=False` turns the warning off.
- `generate_with_outputs` also writes the spectrum as `.txt` and two
  diagnostic plots, of the parameter-space coverage and of the spectrum, to
  `output_dir`.
- A trained generator also fills Teff gaps in a flux cube
  (`sed-tools densify --ml-model`; [Spectral grids](grids.md#densifying-a-flux-cube)).

![Generator diagnostic: parameter coverage](sed_T6969_g4.20_m+0.02_params.png)

![Generator diagnostic: spectrum](sed_T6969_g4.20_m+0.02_spectrum.png)

## The menus

```text
sed-tools ml_completer [--base DIR] [--models-dir DIR]
sed-tools ml_generator [--base DIR] [--models-dir DIR] [--auto --library PATH [--output DIR] [--trials N] [--epochs N]]
```

- `ml_completer` (menu entry 8) trains, lists the trained models and extends
  a grid; `ml_generator` (menu entry 9) trains, generates and lists models.
- Both keep their models where the Python API does: `models` in the grid
  folder, `~/.sed_tools/data/stellar_models/models/` unless `--base` names
  another; `--models-dir DIR` names another folder. Models that SED_Tools
  0.6.0 and earlier kept in `./models` (the folder the command ran in) are not
  moved; when `./models` holds models, a menu prints a line pointing them out,
  and `--models-dir models` uses them.
- The menus ask questions that no option answers, so without a terminal they
  stop with exit status 2. The message names the Python calls that do their
  tasks (`SED.ml_completer()` with `train`, `load` and `extend`;
  `SED.ml_generator()` with `train`, `load`, `generate` and
  `generate_with_outputs`; `MLGenerator.list_models()`) and the interactive
  menu (`sed-tools` with no command). Those calls and `ml_generator --auto`
  run unattended.
- `ml_generator --auto` runs a hyperparameter search with optuna and then
  trains the best model; it needs the `ml-tune` extra as well as `full`.
  `--trials` (default 20) sets the number of search trials and `--epochs`
  (default 100) the longest final training; given as 0, each takes its
  default and the command prints `using defaults: 20 trials, 100 epochs`.
  Without `--output` the generator is saved as
  `sed_generator_<library folder>` in the models folder, and the command
  prints the folder it saved to.
