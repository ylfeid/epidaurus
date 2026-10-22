# Plan and design notes

vite + strict typescript + raw wigs, no runtime dependencies, `node --test` physics tests against a CPU reference solver that
mirrors the shaderss

## physics claim

Declercq, N. F. & Dekeyser, C. S. A. (2007). *Acoustic diffraction effects at the Hellenistic amphitheater of
Epidaurus: Seat rows responsible for the marvelous acoustics.* J. Acoust. Soc. Am. 121(4), 2011–2022.
doi:10.1121/1.2709842 — the periodic seat rows act as a filter that suppresses low-frequency noise and passes
voice frequencies, helped by backscattered waves.

Counterpoints to show honestly: Psarras et al. 2013 (Acta Acust. 99(1) 30–39) measured the theatre; Lokki et
al. 2013 (Acta Acust. 99(1) 40–47, doi:10.3813/AAA.918586) ran 2D/3D FDTD and found the measurements did not
fully support the simulated low-frequency filter. The lab reproduces the mechanism and lets the user judge.

## solver

- linear acoustics, staggered p–v (Yee) grid, SI units, fp32. Courant number c·Δt/Δx = 0.6 (< 1/√2 in 2D).
- split-field PML (Berenger) on p and v, polynomial grading, exponential-free semi-implicit update.
- boundaries: locally reacting surface impedance Z(s) = R + sM + K/s on each air/solid face, discretized with the
  trapezoidal rule (passive for any R, M, K ≥ 0). fitted per material to the octave-band absorption table in
  Rindel 2025 (JASA 157(3) 2042–2066, Table III): stone and audience.
- audience: optional equivalent-fluid layer (rayleigh model, flow resistivity σ) ~1 m thick on the treads,
  σ fitted to the same table.
- source: soft pressure source with per-cell weights × a time signal (point, line, plane wave). Probes record p
  every step into a GPU buffer.

## modes

1. cross-section (main): stage → orchestra → full 55-row cavea, Δx = 2 cm default (1 cm high quality).
2. seat-row cell: periodic in x with a vertical shift (one row = one period), Bloch dispersion and the
   filtering/backscatter spectra vs the grating equation.
3. optional 3D low-frequency wedge, if it fits.

## file structure

```
index.html, validation.html
src/main.ts               lab app
src/validation.ts         validation page
src/ui/charts.ts, colormaps.ts, style.css   (from Antikythera)
src/gpu/solver.ts         buffers, pipelines, stepping, probe readback
src/gpu/renderer.ts       live pressure view
src/shaders/fdtd.wgsl     velocity, pressure, probe kernels
src/shaders/render.wgsl
src/physics/fdtd.ts       grid, CFL, PML profiles, CpuFdtd reference mirroring the shader
src/physics/materials.ts  impedance model, absorption tables and fits, Rayleigh layer
src/physics/analytic.ts   2D Green's function, image sources, reflection coefficients, grating orders
src/physics/spectra.ts    FFT, deconvolution, fractional-octave smoothing, spectrogram, 2D→3D correction
src/physics/cases.ts      validation cases shared by tests (CPU) and the validation page (GPU)
src/physics/theatre.ts    sourced dimensions and the parametric profile → material mask
src/physics/experiments.ts, rows.ts, acoustics.ts   runs, Bloch cell and strip, analysis
src/audio/                dry speech / babble synthesis, Web Audio convolution
src/analysis/             result summary, SVG plots; scripts/figures.ts
tests/                    node --test
```

## rrder

1. solver + validation.
2. theatre geometry, stepped / smooth / audience variants, seat-row cell mode.
3. audio, UI (in Antikythera's design language), README and figures.

## status after step 1

solver, CPU reference, validation page and tests are done (`npm test`: 26 pass; `validation.html`: 7/7 on the GPU).

decisions made along the way:

- audience layer uses porosity as well as flow resistivity. A one-parameter Rayleigh fit wants σ ≈ 180 kPa·s/m²,
  whose penetration depth (~1.5 cm at 500 Hz) no practical grid resolves. With porosity φ and σφ ≤ 10 kPa·s/m²
  the fit is as good (rms 0.09 against Rindel's table) and the layer is resolved.
- phase of measured reflection coefficients is corrected with the scheme's numerical wavenumber, so duct
  dispersion is not counted as boundary error.
- waveform errors along grid axes grow linearly with distance (numerical dispersion of the 2nd-order scheme,
  ~0.04%/cell at 8 cells per wavelength); diagonals are 4× better at Courant 0.6. This sets the lab's
  resolution choice.

geometry sources found so far (step 2):

- Rindel 2025, Table I: phase 1 riser 0.35 m, tread 0.75 m, 25.0°, 34 rows; phase 2 riser 0.38 m (mean),
  26.9°, 55 rows; orchestra 20.6 m. Text: first-row diameter 24.6 m (drain passage).
- Lokki et al. 2013: lower cavea 31 rows modelled, riser 0.367 m, tread 0.746 m.
- W. Dörpfeld & E. Reisch, *Das griechische Theater* (Athens 1896), ch. II.6 "Das Theater in Epidauros",
  pp. 120–133 (public domain, archive.org id `dasgriechischeth00drpf`).... from Dörpfeld's own 1883 survey:
  - orchestra radius 9.77 m inside the limestone threshold, 10.15 m including it (threshold 0.38 m wide);
  - sunken passage/drain between orchestra and first step, one step below the seats: 2.10 m at the nine
    central stairways, 2.84 m at the outermost (three-centred plan, outer wedges ~3.5 m larger radius);
  - lower cavea 12 wedges / 13 stairs, upper probably 22 / 23;
  - proskenion 22.60 m long, reconstructed height 3.53 m (matches Vitruvius' 10–12 ft); skene hall
    19.50 m × 6 m.
  the cross-section's orchestra → first row therefore comes straight from a primary source.
- diazoma width: not in Dörpfeld's text (only on his plan, Fig. 50) and not in Rindel, Lokki or any web
  source checked; the 1.82 m figure is Wikipedia, unsourced. Declercq & Dekeyser reportedly absorbed the
  diazoma into the model as a few extra seat rows (55 → effectively 60). Options for step 2: (a) look for
  Gerkan & Müller-Wiener, *Das Theater von Epidauros* (1961), the standard survey, or Defrasse & Lechat,
  *Épidaure* (1895), in a library/HathiTrust; (b) use 1.82 m flagged as unverified, with a slider and a
  sensitivity check (the filter claim is about the periodic rows, so the result should barely depend on it).
- still open: Rindel's text gives 2 m for the passage via 20.6 → 24.6 m diameters, Dörpfeld 2.10 m at the
  centre. Prefer Dörpfeld (measured) and note the difference.

## status after steps 2 and 3

- geometry follows Dörpfeld & Reisch 1896 for the orchestra (10.15 m with threshold) and the passage
  (2.10 m), Rindel 2025 for the rows; proskenion 3.53 m (Dörpfeld), optional. Diazoma still unverified.
- source signal for theatre runs is the derivative of the Gaussian (zero net mass). A mass-injecting 2D
  source leaves a 1/t pressure tail that a finite recording cuts off.
- two stability fixes found by the audience variant on the GPU, each with a test: air/porous faces take the
  larger density; impedance faces use the density of the fluid beside them (ρ/φ in the audience).
- results (Δx = 2 cm): guided-wave band edge 180 Hz; steps take −6.6 dB (250 Hz) from the voice and
  −11.8 / −8.3 dB (250 / 500 Hz) from crowd noise; audience absorption dominates. See README.
- not done: 3D mode; a 1 cm full-cavea run for the README.
