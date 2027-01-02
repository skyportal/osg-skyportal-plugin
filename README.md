# osg-skyportal-plugin

A SkyPortal AnalysisService that runs light-curve fits ([fiesta](https://github.com/nuclear-multimessenger-astronomy/fiestaEM))
on the [Open Science Grid](https://osg-htc.org/) via HTCondor. SkyPortal POSTs a
request to `/analysis/<name>`; the plugin submits a Condor job to an OSG access
point, polls it, and POSTs the result back to SkyPortal's callback.

## Setup

1. **OSG SciToken** — point `htcondor.scitoken_path` at a valid token for your
   access point (e.g. `ap41.uw.osg-htc.org`).

2. **Configure** — copy `config.yaml.defaults` to `config.yaml` and set at least:
   - `htcondor.collector` / `htcondor.schedd` / `htcondor.project_name`
   - `defaults.singularity_image` — the fiesta image (CVMFS path or OSDF URL)
   - `osdf.output_prefix` — where wrapper jobs write result bundles
   - `auth.incoming_bearer_token` — shared secret SkyPortal sends

3. **Install + run**
   ```bash
   uv sync
   uv run python main.py --config config.yaml
   ```

4. **Register the AnalysisService** in SkyPortal so the UI can call it:
   ```bash
   uv run python register_analysis_service.py \
       --name fiesta_osg \
       --display "Fiesta (OSG)" \
       --listener-url http://<plugin-host>:7100/analysis/fiesta_osg \
       --group-ids 1
   ```

Now "Run analysis" on a SkyPortal source triggers a fit on OSG.

### ALMA cube reduction

Extracts a spectrum at the source position and a moment-0 map from ALMA's
*delivered* products. Register it against the `annotations` input, which is
where SkyPortal's `alma_archive` service records the datasets covering the
source; a request then needs no parameters of its own.

```bash
uv run python register_analysis_service.py \
    --name alma_osg \
    --display "ALMA cubes (OSG)" \
    --listener-url http://<plugin-host>:7100/analysis/alma_osg \
    --input-data-types annotations \
    --optional-params-json '{"aperture_arcsec": ["1.0"], "max_cubes": ["3"]}' \
    --group-ids 1
```

### NGSF spectral fitting

The masking and continuum switches are the ones worth exposing: the fitter's
defaults used to come from whatever the container image was built with, which
is invisible from the source page. `examples/ngsf_osg_parameters.json` holds the
set, with the wording users see.

```bash
uv run python register_analysis_service.py \
    --name NGSF_OSG \
    --display "NGSF (OSG)" \
    --listener-url http://<plugin-host>:7100/analysis/ngsf_osg \
    --analysis-type spectrum_fitting \
    --input-data-types spectra redshift \
    --optional-params-json "$(cat examples/ngsf_osg_parameters.json)" \
    --group-ids 1
```

Re-running this against an existing name updates it in place, so a changed
parameter set does not mean deleting the service and its analyses.

The products are downloaded here and transferred in with the job — the execute
node is not assumed to reach the archive — so it reuses the fiesta image rather
than needing one of its own. Only the delivered products travel (tens of MB);
re-imaging from the raw ASDM would need CASA and is out of scope.

### FLARE photometric classification and anomaly triage

Runs the [FLARE](https://github.com/applecider-ml/flare) hierarchical classifier
(SN Ia, SN CC, SLSN, AGN, TDE, CV) on the source's ZTF photometry with the
catalogue context available at alert time, and returns calibrated probabilities,
the 90% Mondrian prediction set, credibility, the anomaly energy with its
percentile and novelty p-value, and a rule-based triage verdict (`ordinary`,
`needs_spectrum`, `anomaly_review`, `likely_stellar_or_agn`, `insufficient_data`)
as annotations. A SkyPortal redshift, when present, turns the pseudo-absolute
magnitude into a real one. The classifier itself takes milliseconds; the job time
is the catalogue queries (`context: none` skips them). LLM-driven triage is not
wired here yet — it will hook into the SkyPortal assistant separately.

```bash
uv run python register_analysis_service.py \
    --name FLARE_OSG --display "FLARE (OSG)" \
    --listener-url http://<plugin-host>:7100/analysis/flare_osg \
    --input-data-types photometry redshift annotations \
    --optional-params-json "$(cat examples/flare_osg_parameters.json)" \
    --group-ids 1
```

### ASTRANet spectroscopic classification and novelty

Runs [ASTRANet](https://github.com/applecider-ml/astranet) on every spectrum of the
source: a twelve-member ensemble over seven classes (Ia, Ibc, SLSN, II, AGN, CV, TDE),
with the source redshift when SkyPortal has one, and an object-level novelty stage
that returns a p-value and alarms at 1, 5, 10 and 15%. The result carries a
classification, annotations (`astranet_class`, `astranet_prob`, `astranet_novelty_p`,
`astranet_novelty_alarm`) and a one-page PNG report. About 0.3 s per spectrum on CPU.

```bash
uv run python register_analysis_service.py \
    --name ASTRANet_OSG --display "ASTRANet (OSG)" \
    --listener-url http://<plugin-host>:7100/analysis/astranet_osg \
    --input-data-types spectra redshift \
    --optional-params-json "$(cat examples/astranet_osg_parameters.json)" \
    --group-ids 1
```

### survey-sim survey efficiency and population simulations

Runs [survey-sim](https://github.com/nuclear-multimessenger-astronomy/survey-sim)
from its CVMFS container (`/cvmfs/singularity.opensciencegrid.org/nuclear-multimessenger-astronomy/survey-sim:latest`).
Supports two modes (auto-selected from the payload or set via `mode`):

- **`gcn_efficiency`**: when triggered on a `gcn_event`, `survey_sim_staging.py`
  downloads and rasterizes the event's localization skymap and fetches the
  executed observations of `instrument_name` (or a specified `observation_plan_id`)
  from SkyPortal, then the OSG worker computes 2D/3D skymap coverage and simulated
  transient detection efficiency.
- **`population_sim`**: runs `SimulationPipeline` (and optional
  `KilonovaImposterAnalysis`) over the `ztf_boom` survey (downloaded on the worker)
  or staged observations.

```bash
uv run python register_analysis_service.py \
    --name SURVEY_SIM_OSG --display "survey-sim (OSG)" \
    --listener-url http://<plugin-host>:7100/analysis/survey_sim_osg \
    --analysis-type meta_analysis \
    --input-data-types \
    --optional-params-json "$(cat examples/survey_sim_osg_parameters.json)" \
    --group-ids 1
```

### Roman WFI prism and grism spectra

Runs [roman-slitless](https://github.com/skyportal/roman-slitless) from its CVMFS
container (`/cvmfs/singularity.opensciencegrid.org/skyportal/roman-slitless:latest`)
on every Roman L2 prism or grism exposure covering the source. The worker reads the
exposures from MAST with ranged GETs, about 40 MB of each 200 MB file, and queries
Gaia, 2MASS and the Legacy Surveys itself, so nothing is staged on the plugin host.
The trace geometry comes from Gaia stars on the same frame and the flux scale is tied
to 2MASS. Exposures are combined per element and per visit, since a transient changes
between visits.

Each visit's spectrum is returned in the results as a ready `/api/spectra` body (Å,
erg/s/cm²/Å) without `instrument_id` or `group_ids`, which differ per instance. A plot
per visit and annotations (`roman_prism_J_AB`, `roman_prism_snr_per_bin`, ...) for the
latest visit in each element come with it. Before submitting, the plugin asks MAST
whether any exposure covers the position and refuses the request if none does.
The host's light is modelled from Roman images of the position, or from the Legacy
Surveys where there are none. A visit whose spectrum could be host residuals goes in
`undetected` instead of `spectra`, and its exposures in `failed`.

```bash
uv run python register_analysis_service.py \
    --name ROMAN_SLITLESS_OSG --display "Roman prism/grism spectra (OSG)" \
    --listener-url http://<plugin-host>:7100/analysis/roman_slitless_osg \
    --analysis-type meta_analysis \
    --input-data-types \
    --optional-params-json "$(cat examples/roman_slitless_osg_parameters.json)" \
    --group-ids 1
```

### Roman WFI forced photometry

Measures the flux left at the source's position after subtracting earlier Roman images,
with [roman-phot](https://github.com/boom-astro/skydiff/tree/main/phot). In each filter,
two exposures of every visit (half a day at most) between `start_date` and `end_date` are
measured against up to six images from the first 10 days of the position, whatever the dates,
and the fluxes against each are averaged. If none of those images gives a flux, later ones are
tried. A visit whose two exposures give no flux, mostly because of bad pixels, is measured
again with up to four more. Fluxes come out too low when the transient is already in the images
subtracted; `templates_from` and `templates_to` give their dates. The longest exposures of a visit are used, then those with the source furthest from the
detector's edge. The worker measures four filters at a time and downloads the next images
meanwhile, only the part of each file that it reads. Where the transient is bright enough, its
position is measured from the difference images and the fluxes are taken there; filters where it
is too faint use the position from the filter that shows it best.

`results.photometry` holds one point per exposure: `mjd`, `filter`, `flux` and `fluxerr` in
nJy (`zp` 31.4), the image and templates used, and how far (`zp_offset`, mag) its zero point is
from the other images' by `zp_stars` shared stars; with 0 stars it was not checked. `ref_flux` is
the flux at the same place in those templates: for an AGN or a variable star, `ref_flux` + `flux`
is its brightness, with any light of the host under it. It is null under bad pixels. Exposures
left out, and why, are listed per filter in `results.bands`. SkyPortal's Roman follow-up API (`ROMANAPI`) starts this service
and saves the points. A request runs for about 2 minutes in one filter and 7 in every filter, but
it can wait hours for a slot, so register the service with a `--timeout` of a day.

The image is published by [boom-astro/skydiff](https://github.com/boom-astro/skydiff) on every
merge; [`containers/README.md`](containers/README.md) says how to move to a newer one.

```bash
uv run python register_analysis_service.py \
    --name ROMAN_FORCED_PHOT_OSG --display "Roman forced photometry (OSG)" \
    --listener-url http://<plugin-host>:7100/analysis/roman_forced_phot_osg \
    --analysis-type meta_analysis \
    --input-data-types \
    --optional-params-json "$(cat examples/roman_forced_phot_osg_parameters.json)" \
    --timeout 86400 \
    --group-ids 1
```

### ZTF forced photometry

Measures the flux left at the source's position in ZTF's images after subtracting an image from
before the requested dates, with the same program as for Roman. In each filter, the newest
`max_images` exposures between `start_date` and `end_date` are measured, each field and quadrant
with its own image to subtract. That is IPAC's reference if its last exposure is at least 30 days
older than the first one measured, else the average is taken over five deep, sharp exposures that
are. The worker downloads 12' cutouts, with two connections because IRSA refuses more from one
address.

`results.photometry` holds one point per exposure, like Roman's, with the exposure's `programid`
(1 public, 2 partnership, 3 Caltech) and whether it is `released`. The points of a filter in one
field and quadrant share the errors of the image subtracted: for a supernova on a bright galaxy,
they were up to 4 µJy off together. Downloads take about 2 s per exposure, and the measurement
less than 1 s.

With `stack_days`, the points are weighted means over windows of that many days, by field and
quadrant, each window starting with an exposure. Up to 60 exposures from at least 30 days before
the first one measured are measured too. Their mean is taken off, as it holds the errors of the
image subtracted, and their scatter widens the errors if those are too small. With fewer than 10,
neither is done and the message says so. On ZTF images of 120 supernovae, stacks of 30 days at
galaxies without a source scattered by 1.06 times their errors, and by 2.2 times without the
baseline. They reach about magnitude 21.7 in r (5 sigma), a week 21.5.

Without a login, IRSA only gives released images, about two months after a public exposure. With
the username and password of an account that sees partnership images, those are measured too. The
login is taken from the request's inputs (`irsa_username`, `irsa_password`) or from `irsa` in the
config. The plugin logs in once and drops the password before anything is stored; the job gets
the session cookies in a file of its own, which is deleted when the job has read it. If IRSA
refuses the login, the request fails instead of falling back on released images. Do not add the
login to the form of the service, where SkyPortal would show and store it. SkyPortal must limit
who sees points that are not `released`; `results.not_released` counts them.

```bash
uv run python register_analysis_service.py \
    --name ZTF_FORCED_PHOT_OSG --display "ZTF forced photometry (OSG)" \
    --listener-url http://<plugin-host>:7100/analysis/ztf_forced_phot_osg \
    --analysis-type meta_analysis \
    --input-data-types \
    --optional-params-json "$(cat examples/ztf_forced_phot_osg_parameters.json)" \
    --timeout 86400 \
    --group-ids 1
```

## How it works

- Service bridges, wrappers, and staging helpers live under `services/`, grouped
  by domain (`lightcurves/`, `classifiers/`, `spectroscopy/`, `gw/`, `imaging/`,
  `surveys/`); `main.py`, `osdf.py`, and `register_analysis_service.py` stay at
  the repo root.
- Submits a wrapper job (e.g. `services/lightcurves/fiesta_wrapper.py` +
  `fiesta_bridge.py`) to the OSG AP; HTCondor transfers each file flat into the
  worker's cwd. Set `batch.enabled` to coalesce many requests into one submit
  (itemdata).
- An async poller tracks jobs via `condor_q`/`condor_history` and POSTs the
  result (model light curves + posteriors) back to `callback_url`.
- The schedd **is** the state store: jobs are stamped with `+SkyPortal*`
  ClassAds, and `rehydrate_jobs` rebuilds the in-memory table on restart.
- `GET /jobs` / `GET /jobs/<cluster_id>` — debug introspection.

Tests: `uv run pytest`. Deployment recipe (image, k8s): `skyportal-nrp/osg/`.
