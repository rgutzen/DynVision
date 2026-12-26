# CIRCE — open laminar datasets

Status: E2, 2026-12-26. Feeds C10 (`results.md`) and fills gaps G1 and G2
of [targets.md](targets.md) §9. Log entry: [log/E2.md](log/E2.md).

This file lists open recordings from macaque V1 and V4 with laminar
resolution. For each it gives the stimuli, the time resolution, the access
and license, the size, and whether CIRCE's populations can be compared with
it in time and by layer. It ends with a recommendation. Each claim carries a
source or a label, as [README.md](README.md) §Format says. **Data** means
the agent read the value from the dataset's files in this item. **Record**
means the value comes from the dataset's DataCite or DANDI record. The
sources and their check status are in §Sources.

## What a usable dataset must have

A dataset counts as feasible when it meets five criteria:

1. **Species and area.** Macaque V1 or V4.
2. **Layers.** A linear array or a Neuropixels probe inserted perpendicular
   to the cortex, and a layer assignment. CIRCE has three populations per
   area. The data's supragranular, granular and infragranular compartments
   map onto `L23`, `L4` and `L56`. Layers 4A/B count as `L23`, because
   CIRCE's `L4` stands for 4C (decisions.md, 2026-11-12).
3. **Time.** Responses in bins of 10 ms or less, per trial or per condition.
   At k = 10 (targets.md §Model time), one model step of 2 ms is 20 ms of
   cortex. A 10 ms bin therefore resolves half a model step (*inference*).
4. **Access.** Downloadable without a request to the authors.
5. **Stimulus.** A stimulus that a CIRCE test experiment can reproduce.

## Candidates

Feasibility grades: **high** meets all five criteria; **partial** misses
one, named in the last column; **low** misses two or more.

| # | Dataset | Areas | Stimulus | Time resolution | Layers | Access, license | Size | Feasibility |
|---|---|---|---|---|---|---|---|---|
| D1 | Nurminen, Bijanzadeh & Angelucci (Dryad `hqbzkh1x4`) | V1 | drifting gratings, 0.1–26° diameter; 500 ms on | 1 ms spike counts per trial (record) | SG, G, IG per unit, from CSD | Dryad, CC0 | 1.4 GB | **high**; anesthetized |
| D2 | Gieselmann & Thiele (Newcastle `17136182`) | V1 | square-wave gratings, 6 diameters 0.5–15°; 500 ms on, 500 ms off | raw 32 kHz recordings | 16 contacts, 4C aligned by CSD in the paper; must be redone from raw data | Newcastle University (figshare), CC BY 4.0 | 6.6 GB | **high**; raw data need a pipeline |
| D3 | Global/Local Oddball, macaque (DANDI `001838`) | V1, V2, V3, V4, TEO, MT, MST, FEF, PFC | drifting gratings, ~517 ms on, ~1.03 s onset to onset, sequences of 4 | MUAe at 1 kHz, continuous (data) | none in the files; 128-contact probes | DANDI, CC BY 4.0, streamable | 642 GB, 20 files | **high per area, low per layer** |
| D4 | Zhu, Oh, Trepka, Chen & Moore (Dryad `7m0cfxq94`) | V1 | border-ownership squares (8°) and gratings in the RF | 1 ms spikes, −300 to +500 ms per trial (record) | 5/6, 4C, 4A/B, 2/3 per neuron, from CSD and histology | Dryad, CC0 | 20 MB | **partial**; anesthetized; the stored window ends before stimulus offset (the paper counts spikes up to 1 s after onset) |
| D5 | Trepka et al. (Dryad `x3ffbg7p2`) | V1 | drifting gratings, orientations | spike data (content not inspected) | laminar compartments in the paper | Dryad, CC0 | 233 MB | **partial**; anesthetized; orientation only |
| D6 | Mitchell et al. (Zenodo `8161772`) | V1 | gratings, 6 contrasts 0–0.9, monocular and binocular; 250 ms on, 300 ms off | content not inspected | depth from CSD and spectra | Zenodo, CC BY 4.0 | not in the record | **partial**; content unknown |
| D7 | Westerberg et al., V4 laminar (Dryad `djh9w0w15`, `s1rn8pk9t`, `3r2280gh4`, `9ghx3ffm4`; Zenodo `19512221`) | V4 | visual search arrays: colored disks or T/L shapes; attention task | MUA, LFP, CSD (records) | L2/3, L4, L5/6, aligned by the L4 sink | Dryad CC0; Zenodo CC BY 4.0 | 3.6–33 GB per Dryad set | **partial**; task stimulus |
| D8 | van Kempen, Boyd & Thiele (G-Node `b0mnn2`) | V1 and V4, simultaneous | three colored gratings; attention task with dimming | MUA and LFP (paper); content not inspected | 16 contacts per area, CSD | G-Node GIN, CC BY-NC-SA 4.0 | 31 GiB | **partial**; task stimulus |
| D9 | Hidalgo, Ponce & Kreiman (OSF `9gz6f`) | V1 and V4 | full-field checkerboard; rest | MUAe (record) | "64-channel laminar probe" (record); layer use not checked | OSF, CC BY 4.0 | not in the record | **partial**; one monkey |
| D10 | Namima et al. (DANDI `001357`) | V4 | shapes (120) and textures (40 × 3) | spike times per unit (data) | unit depth along the probe (data); no layer labels | DANDI, CC BY 4.0 | 0.24 GB | **partial**; no layer boundaries |
| D11 | Westerberg et al. 2019; Carlson et al. 2023, 2026 (Maier lab, Zenodo) | V1 | repeated gratings; dichoptic gratings | stimulus-locked MUA (records) | CSD-aligned depth | Zenodo, CC BY 4.0 or MIT | not in the records | **low**; dichoptic stimuli; 2019 data not found |
| D12 | Thiele lab, other: Ferro et al. (G-Node `824cgx`); Gieselmann & Thiele V4 (figshare `21972911`) | V1, V4 | attention task | LFP only (824cgx); spikes (21972911) | 16 contacts | CC BY-NC-SA 4.0; CC BY 4.0 | 5.7 GiB; 81 MB | **low**; LFP only or one monkey and a task |
| D13 | Mendoza-Halliday et al. (Dryad `9w0vt4bnp`) | V4, MT, MST, LIP, 7A, LPFC | — | relative LFP power and CSD per probe | spectrolaminar motif | Dryad, CC0 | 1.5 GB | **low**; no stimulus time series of spiking |

**Not open, as of 2026-12-26:**

- **Nandy, Nassi & Reynolds 2017 (V4).** The paper has no data statement.
  A later paper from the same lab states that its raw data are "available
  upon request" (Das et al. 2024). Its Dryad set (`ffbg79d2w`) holds only
  binned dependency tables.
- **Self et al. 2013 (V1, figure-ground).** No dataset found in DataCite.
- **Mackey et al. 2026.** Its DANDI set `001283` is an empty draft (record:
  0 files).
- **Westerberg et al. 2019 (V1 repetition).** No dataset found in DataCite.

**Not laminar, but relevant to gap G1.** These record from V1, V4 and IT in
one study, with arrays that sample one depth. They give area latencies, not
layer latencies.

- **THINGS ventral stream spiking dataset (TVSD).** V1, V4 and IT;
  >25,000 natural images; "high-channel-count implants" (Papale et al. 2025,
  abstract). The data host and license were not checked.
- **Xiao et al. 2024 (DANDI `000628`).** V1, V2, V4, PIT, CIT and AIT during
  free viewing of natural images; 13 monkeys, 52.7 GB, CC BY 4.0 (record).
  The array type is **from memory**.

## The three strongest candidates

### D1 · Size tuning across V1 layers (Nurminen et al.)

- **Recording.** 24-channel linear arrays, 100 µm spacing, perpendicular to
  V1, in two sufentanil-anesthetized, paralyzed macaques (*M.
  fascicularis*); 5 penetrations (Nurminen et al. 2026, full text).
- **Layers.** CSD analysis located 4C as the earliest current sink; SG and
  IG are the layers above and below it (Nurminen et al. 2026). The file
  stores a `layer` label per unit (record).
- **Stimulus.** Drifting sinusoidal gratings at 100% contrast, diameters
  0.1° to 26°, 500 ms on, 750 ms between stimuli (Nurminen et al. 2026).
- **Content.** `selectedData_MUA_lenient_400ms_macaque_July-2020.pkl`
  holds every recorded multi-unit. Per unit: spike counts per trial and
  diameter, and 1 ms binned counts with 400 ms before, 500 ms during and
  100 ms after the stimulus (record). The paper's population analyses used
  31 SG, 15 G and 36 IG multi-units (Nurminen et al. 2026).
- **Comparison.** It measures what B3's `sizetuning` experiment and H3 ask:
  surround suppression per layer. The same trials give the onset per layer
  (H5, V1 part) and the first 100 ms of decay after offset (G2, short). The
  data are a subset of Bijanzadeh et al. (2018), whose latencies targets.md
  §2 already uses (Nurminen et al. 2026).
- **Limits.** Anesthesia, and multi-units only. The 100 ms after offset are
  10 model ms at k = 10; decay to 1/e in V1 takes 35–60 ms (targets.md §3),
  so the window holds it (*inference*).

### D2 · Size tuning in awake V1 (Gieselmann & Thiele)

- **Recording.** 16-contact laminar probes in V1 of two awake, fixating
  macaques; 24 experiments after rejection (Gieselmann & Thiele 2022, full
  text).
- **Stimulus.** Square-wave gratings in 6 diameters (0.5°, 0.75°, 1.5°, 3°,
  7°, 15°), each 500 ms on after 500 ms blank, 3–4 per trial (Gieselmann &
  Thiele 2022).
- **Content.** Original recordings in Neuralynx and Cortex binary formats,
  with event files (Gieselmann & Thiele 2022, data availability statement).
  The paper derived MUAe and CSD and aligned depth to 4C.
- **Comparison.** Awake replication of D1's size tuning. The 500 ms blank
  after each grating gives decay per layer (G2) over a full window. The
  paper reports that supragranular responses lag by up to 20 ms, and that
  layer 6 responds early (Gieselmann & Thiele 2022).
- **Limits.** The raw format needs a pipeline: MUAe extraction, CSD, layer
  alignment. That costs more than D1 (*estimate*: days, not hours).

### D3 · Multi-area MUAe with repeated gratings (Global/Local Oddball)

- **Recording.** High-density laminar probes in two macaques, in sessions
  that pair areas, e.g. V1 with V4, or V4 with TEO (data, electrode
  locations of all 20 files). Probes carry 32 or 128 contacts. In session
  `230630` the pitch is 25 µm (PFC probe) and 40 µm (V4 and V1 probes)
  (data). The device description says "PlexonV32" also for the 128-contact
  probes, which contradicts the channel count (data; the record is wrong or
  incomplete).
- **Stimulus.** Drifting gratings at contrast 0.8, 2 Hz, orientation 45° or
  135°; median 517 ms on; onsets every ~1.03 s; sequences of four, with the
  fourth either repeated or an oddball (data, session `230630`, 5,697
  presentations). The study is a no-report task (Westerberg et al. 2024,
  preprint).
- **Content.** Only MUAe (band-pass 500–5,000 Hz, rectified, low-pass
  200 Hz, sampled at 1 kHz), eye and pupil tracking, photodiode events and
  the trial table (data). No file has an LFP or raw acquisition series, the
  two files inspected in full have no units table, and the electrode tables
  give areas, not layers (data).
- **Access.** The files can be read remotely in slices; no full download is
  needed. Reading 700 ms × 128 channels took 0.4 s (data). The mean over
  150 first presentations shows a visual response on the probe labeled
  "V3, V1": half-maximum at 73 ms and peak at 86 ms after the trial-table
  time (data; the trial-table time is an event code, not the photodiode).
- **Comparison.** Per area it gives onset latency, decay in the 500 ms
  gap, and repetition suppression across the four presentations. Monkey C31
  has V1 (probe labeled "V3, V1"), V4 and TEO in one paradigm (data). That fills G1 partly: TEO is
  posterior inferotemporal cortex, and CIRCE's IT merges PIT and AIT
  (decisions.md, 2026-11-12).
- **Limits.** Layer assignment would have to come from the MUAe depth
  profile alone, e.g. the earliest onset as 4C. Without CSD that is weak
  (*inference*). Repetition suppression maps onto CIRCE's `interval`
  experiment only approximately: the gap is fixed at ~510 ms (data).

## What CIRCE needs for the comparison

Each need names where it lives. Items that do not exist yet are proposals
for the orchestrating session.

1. **Grating stimuli.** CIRCE's test experiments show ImageNette images;
   B3's `sizetuning` shows them through an aperture (SPECS B3). D1–D3 use
   gratings. Two routes:
   - **Shape-only comparison, no new code.** Compare dimensionless measures:
     the suppression index, and the diameter of peak response divided by
     the RF diameter. Both are defined for any stimulus (*inference*). The
     image aperture and the grating will still give different suppression
     strengths, because natural images carry broadband, less homogeneous
     surrounds (*inference*).
   - **A grating loader.** A `StimulusGrating` in
     `dynvision/data/dataloader.py`: sinusoidal grating in a circular
     aperture, with diameter, contrast, orientation and drift as
     parameters. A temporal frequency scales by k: D3's 2 Hz drift is one
     cycle per 500 ms, so one cycle per 50 model ms, or 25 steps at
     dt = 2 ms (*inference*). Gratings lie outside the training
     distribution; the comparison must state this.
2. **Size in model units.** The data give degrees. CIRCE's degrees-per-pixel
   assumption (C11) converts them. Normalizing each diameter by the
   population's measured RF diameter avoids the assumption, as D1's paper
   does (Nurminen et al. 2026). C5's analysis step then needs an RF estimate
   per population: the smallest aperture that gives the peak response.
3. **Time conversion.** Latencies relative to V1 L4, durations divided by k
   (targets.md §Model time). D1's 500 ms stimulus is 50 model ms at k = 10;
   B3's `tstim` of 60 ms is close. D1's 100 ms after offset is 10 model ms;
   B3's `tidle` of 30 ms covers it.
4. **Response measure.** Multi-unit rate at the RF center corresponds to
   B3's `response_resolution: center` (*inference*). Both sides need a
   baseline subtracted: CIRCE has no spontaneous activity (progress.md,
   I31), cortex does. Normalize each curve to its response at the RF
   diameter, as D1's paper does.
5. **A reduction script for the data.** It turns D1 into per-layer curves:
   size tuning, onset latency, time to peak, decay after offset, with
   bootstrap intervals. It runs locally (1.4 GB; *estimate*: minutes). It
   writes targets in the format of targets.md. Proposed as a new Track E
   item ("E3 · reduce D1 to per-layer targets"), before C10.
6. **The download.** Dryad's API refused anonymous file downloads (HTTP 401,
   "must have current bearer token"); the landing page loads. The user
   downloads D1 through the browser, or gives the agent a Dryad API token.
   DANDI (D3, D10) streams anonymously (data).

## Recommendation

**Use D1 first, then D3. Add D2 if D1's anesthesia becomes the
objection.**

- **D1 is the best match.** It meets all five criteria. It needs no
  pipeline: layer labels and 1 ms trial data are in the files (record). Its
  manipulation is B3's experiment, so it tests H3 directly. It is small and
  CC0. Its one limit is anesthesia. The same preparation showed laminar
  differences in surround suppression and its timing (Bijanzadeh et al.
  2018, targets.md §2), so the effect H3 needs is present under it.
- **D3 covers the hierarchy.** Per area it gives onset, decay and
  repetition suppression for V1, V2, V4 and TEO in one paradigm (data).
  Remote reading makes it local work: ~0.4 s per presentation and probe
  (data), so ~40 min for one probe in one session (*estimate*). It cannot
  answer layer questions.
- **D2 checks D1 in awake animals.** It costs a pipeline. It is worth it
  if C10 finds a mismatch that anesthesia could explain, or if G2 needs a
  decay window longer than 100 ms.
- **For V4 layers, D7 is the only option with layer labels.** Use its
  responses to a distractor in the RF, which the task does not select
  (Westerberg et al. 2022). They give the V4 laminar onset order: the
  earliest sink in L4, then prolonged sinks in L2/3 (Westerberg et al.
  2022).
- **Not now:** the attention datasets (D8, D12), the dichoptic datasets
  (D11), and LFP-only sets (D13). Their stimuli or signals have no CIRCE
  counterpart.

CIRCE does not exist as a trained model yet (progress.md). The comparison
belongs to C10, after C7. The reduction of D1 (need 5) can run before that.

## Sources

Checked on 2026-12-26. Papers against the PubMed record (via Europe PMC) or
the Crossref record: title, authors, journal, year, DOI. Datasets against
their DataCite or DANDI record: title, creators, license, size. The last
column states what was read, as in [references.md](references.md). "Data"
means the agent read the files.

| Reference | Used for | Checked |
|---|---|---|
| Carlson BM, Mitchell BA, Dougherty K, Westerberg JA, Cox MA, Maier A (2023). Does V1 response suppression initiate binocular rivalry? *iScience* 26:107359. [doi:10.1016/j.isci.2023.107359](https://doi.org/10.1016/j.isci.2023.107359). Data: [doi:10.5281/zenodo.8011410](https://doi.org/10.5281/zenodo.8011410) | D11: dichoptic gratings, CSD-aligned V1 MUA | full text; dataset: record |
| Carlson BM, Mitchell BA, Westerberg JA, Poggi PG, Woodman G, Maier A (2025). V1 interlaminar coherence decreases with interocular conflict. *bioRxiv* (preprint). [doi:10.1101/2025.10.04.680461](https://doi.org/10.1101/2025.10.04.680461). Data: [doi:10.5281/zenodo.18602727](https://doi.org/10.5281/zenodo.18602727) | D11 | record; dataset: record |
| Das A, Sheffield AG, Nandy AS, Jadi MP (2024). Brain-state mediated modulation of inter-laminar dependencies in visual cortex. *Nat Commun* 15:5105. [doi:10.1038/s41467-024-49144-w](https://doi.org/10.1038/s41467-024-49144-w). Data: [doi:10.5061/dryad.ffbg79d2w](https://doi.org/10.5061/dryad.ffbg79d2w) | Nandy lab raw data on request; Dryad holds tables | full text (data statement); dataset: record |
| Ferro D, van Kempen J, Boyd M, Panzeri S, Thiele A (2021). Directed information exchange between cortical layers in macaque V1 and V4 and its modulation by selective attention. *PNAS* 118:e2022097118. [doi:10.1073/pnas.2022097118](https://doi.org/10.1073/pnas.2022097118). Data: [doi:10.12751/g-node.824cgx](https://doi.org/10.12751/g-node.824cgx) | D12: LFP only | full text (data statement); dataset: record |
| Gieselmann MA, Thiele A (2022). Stimulus dependence of directed information exchange between cortical layers in macaque V1. *eLife* 11:e62949. [doi:10.7554/eLife.62949](https://doi.org/10.7554/eLife.62949). Data: [doi:10.25405/data.ncl.17136182.v1](https://doi.org/10.25405/data.ncl.17136182.v1) | D2: awake, sizes, timing, format, laminar latencies | full text; dataset: record |
| Gieselmann MA, Thiele A (2023). Dataset of linear-array recordings from macaque V4 during a selective attention task. figshare. [doi:10.6084/m9.figshare.21972911.v2](https://doi.org/10.6084/m9.figshare.21972911.v2) | D12 | record |
| Hidalgo D, Dellaferrera G, Ramos-Traslosheros G, Xiao W, Ponce CR, Papadopouli M, Smirnakis S, Kreiman G (2024). Trial-by-trial inter-areal interactions in visual cortex in the presence or absence of visual stimulation. *bioRxiv* (preprint). [doi:10.1101/2024.12.05.626981](https://doi.org/10.1101/2024.12.05.626981). Data: [doi:10.17605/osf.io/9gz6f](https://doi.org/10.17605/osf.io/9gz6f) | D9 | abstract; dataset: record (OSF API refused access) |
| Mackey CA, Duecker K, Neymotin S, Dura-Bernal S, et al. (2026). Is there a ubiquitous spectrolaminar motif of local field potential power across primate neocortex? *Nat Neurosci* 29:279–83. [doi:10.1038/s41593-025-02167-y](https://doi.org/10.1038/s41593-025-02167-y). Data: DANDI `001283` (draft) | not open: empty draft | record; DANDI record |
| Mendoza-Halliday D, Major AJ, Lee N, Lichtenfeld MJ, et al. (2024). A ubiquitous spectrolaminar motif of local field potential power across the primate cortex. *Nat Neurosci* 27:547–60. [doi:10.1038/s41593-023-01554-7](https://doi.org/10.1038/s41593-023-01554-7). Data: [doi:10.5061/dryad.9w0vt4bnp](https://doi.org/10.5061/dryad.9w0vt4bnp) | D13: content of the Dryad set | full text (data statement); dataset: record |
| Mitchell BA, Carlson BM, Westerberg JA, Cox MA, Maier A (2023). A role for ocular dominance in binocular integration. *Curr Biol* 33:3884–3895.e5. [doi:10.1016/j.cub.2023.08.019](https://doi.org/10.1016/j.cub.2023.08.019). Data: [doi:10.5281/zenodo.8161772](https://doi.org/10.5281/zenodo.8161772) | D6: contrasts, timing, laminar probes | full text; dataset: record (Zenodo not reachable from this machine) |
| Namima T, Kempkes E, Zamarashkina P, Owen N, Pasupathy A (2025). High-density recording reveals sparse clusters (but not columns) for shape and texture encoding in macaque V4. *J Neurosci* 45:e1893232024. [doi:10.1523/JNEUROSCI.1893-23.2024](https://doi.org/10.1523/JNEUROSCI.1893-23.2024). Data: DANDI [`001357`](https://doi.org/10.48324/dandi.001357/0.261006.2007) | D10 | abstract; dataset: data (units table of one file) |
| Nandy AS, Nassi JJ, Reynolds JH (2017). Laminar organization of attentional modulation in macaque visual area V4. *Neuron* 93:235–46. [doi:10.1016/j.neuron.2016.11.029](https://doi.org/10.1016/j.neuron.2016.11.029) | not open: no data statement | full text |
| Nurminen L, Bijanzadeh M, Angelucci A (2026). Size tuning of neural response variability in laminar circuits of macaque primary visual cortex. *eLife* 15:e86334. [doi:10.7554/eLife.86334](https://doi.org/10.7554/eLife.86334). Data: [doi:10.5061/dryad.hqbzkh1x4](https://doi.org/10.5061/dryad.hqbzkh1x4) | D1: recording, layers, stimuli, unit counts; file content | full text; dataset: record (README text and file list) |
| Papale P, Wang F, Self MW, Roelfsema PR (2025). An extensive dataset of spiking activity to reveal the syntax of the ventral stream. *Neuron* 113:539–553.e5. [doi:10.1016/j.neuron.2024.12.003](https://doi.org/10.1016/j.neuron.2024.12.003) | TVSD: V1, V4, IT; G1 route | abstract |
| Self MW, van Kerkoerle T, Supèr H, Roelfsema PR (2013). Distinct roles of the cortical layers of area V1 in figure-ground segregation. *Curr Biol* 23:2121–9. [doi:10.1016/j.cub.2013.09.013](https://doi.org/10.1016/j.cub.2013.09.013) | not open: no dataset found | record |
| Trepka EB, Zhu S, Xia R, Chen X, Moore T (2022). Functional interactions among neurons within single columns of macaque V1. *eLife* 11:e79322. [doi:10.7554/eLife.79322](https://doi.org/10.7554/eLife.79322). Data: [doi:10.5061/dryad.x3ffbg7p2](https://doi.org/10.5061/dryad.x3ffbg7p2) | D5: anesthesia, gratings | full text; dataset: record |
| van Kempen J, Gieselmann MA, Boyd M, Steinmetz NA, Moore T, Engel TA, Thiele A (2021). Top-down coordination of local cortical state during selective attention. *Neuron* 109:894–904.e8. [doi:10.1016/j.neuron.2020.12.013](https://doi.org/10.1016/j.neuron.2020.12.013). Data: [doi:10.12751/g-node.b0mnn2](https://doi.org/10.12751/g-node.b0mnn2) | D8: task, probes, CSD | full text; dataset: record |
| Westerberg JA, Cox MA, Dougherty K, Maier A (2019). V1 microcircuit dynamics: altered signal propagation suggests intracortical origins for adaptation in response to visual repetition. *J Neurophysiol* 121:1938–52. [doi:10.1152/jn.00113.2019](https://doi.org/10.1152/jn.00113.2019) | D11: no dataset found | abstract |
| Westerberg JA, Sigworth EA, Schall JD, Maier A (2021). Pop-out search instigates beta-gated feature selectivity enhancement across V4 layers. *PNAS* 118:e2103702118. [doi:10.1073/pnas.2103702118](https://doi.org/10.1073/pnas.2103702118). Data: [doi:10.5061/dryad.3r2280gh4](https://doi.org/10.5061/dryad.3r2280gh4) | D7 | abstract; dataset: record |
| Westerberg JA, Schall MS, Maier A, Woodman GF, Schall JD (2022). Laminar microcircuitry of visual cortex producing attention-associated electric fields. *eLife* 11:e72139. [doi:10.7554/eLife.72139](https://doi.org/10.7554/eLife.72139). Data: [doi:10.5061/dryad.djh9w0w15](https://doi.org/10.5061/dryad.djh9w0w15) | D7: stimuli, 32-channel probes, CSD alignment | full text; dataset: record |
| Westerberg JA, Schall JD, Woodman GF, Maier A (2023). Feedforward attentional selection in sensory cortex. *Nat Commun* 14:5993. [doi:10.1038/s41467-023-41745-1](https://doi.org/10.1038/s41467-023-41745-1). Data: [doi:10.5061/dryad.s1rn8pk9t](https://doi.org/10.5061/dryad.s1rn8pk9t) | D7: earliest response in L4 | full text; dataset: record |
| Herrera B, Westerberg JA, Schall MS, Maier A, Woodman GF, Schall JD, Riera JJ (2022). Resolving the mesoscopic missing link: biophysical modeling of EEG from cortical columns in primates. *NeuroImage* 263:119593. [doi:10.1016/j.neuroimage.2022.119593](https://doi.org/10.1016/j.neuroimage.2022.119593). Data: [doi:10.5061/dryad.9ghx3ffm4](https://doi.org/10.5061/dryad.9ghx3ffm4) | D7 | abstract; dataset: record |
| Westerberg JA, Maier A, Schall J (2026). Laminar electrophysiology of primate visual cortex during priming of pop-out visual search. Zenodo. [doi:10.5281/zenodo.19512221](https://doi.org/10.5281/zenodo.19512221) | D7: EEG, MUA, LFP, CSD | record |
| Westerberg JA, Xiong YS, Sennesh E, Nejat H, et al. (2024). Hierarchical substrates of prediction in visual cortical spiking. *bioRxiv* (preprint). [doi:10.1101/2024.10.02.616378](https://doi.org/10.1101/2024.10.02.616378) | D3: paper of the dataset; no-report task | abstract (Crossref) |
| Xiao W, Sharma S, Kreiman G, Livingstone M (2024). Extracellular recording along macaque ventral visual pathway during natural image free viewing. DANDI. [doi:10.48324/dandi.000628/0.240501.1912](https://doi.org/10.48324/dandi.000628/0.240501.1912) | G1 route | record |
| Xiong YS (2026). Global/Local Oddball project macaque monkey multi-area neurophysiology. DANDI. [doi:10.48324/dandi.001838/0.260617.2033](https://doi.org/10.48324/dandi.001838/0.260617.2033) | D3: areas, probes, signals, stimuli, timing | data (electrode tables of all 20 files; trial table and MUAe of session `230630`) |
| Zhu S, Oh YJ, Trepka EB, Chen X, Moore T (2026). Dependence of contextual modulation in macaque V1 on interlaminar signal flow. *eLife* 13:RP103255. [doi:10.7554/eLife.103255](https://doi.org/10.7554/eLife.103255). Data: [doi:10.5061/dryad.7m0cfxq94](https://doi.org/10.5061/dryad.7m0cfxq94) | D4: anesthesia, stimuli, layer assignment; file content | full text; dataset: record (README text) |
