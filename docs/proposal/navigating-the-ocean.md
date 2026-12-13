# Navigating the Ocean: What Information Does the Sea Offer a Navigator?

Research proposal (draft) · 3 Dec 2026 · Osnat Weissberg

*Exported from the living doc on claude.ai: <https://claude.ai/artifact/Xmwm8JLFFrSqCvTm6ps1q7>. Edit there and re-export, or edit here; the two do not sync.*

## Summary

We will measure how much navigational information the ocean itself offers, and at what scale, depth and precision a marine animal could use it. Using global ocean datasets, starting with the NOAA World Ocean Atlas 2023 (WOA23), we treat every candidate cue as a mapped field with realistic noise. We ask three questions of it: *Where am I? Where should I go? Am I there yet?*

The approach is a progression of models. We begin with no cues, then add one cue at a time, and score every model with the same localisation and guidance statistics. Baselines bracket the scores: a random-guess floor, a noise-free ceiling, and the geomagnetic field, a cue animals are known to use. The outputs are a reusable framework, global maps of where the ocean is navigable, and a series of papers on marine navigation, with implications for navigating underwater without GPS.

## Background and motivation

Many marine animals cross thousands of kilometres and return to specific places: eels to the Sargasso Sea, salmon to their natal rivers, sea turtles to natal beaches, tuna to spawning grounds. How they do it is only partly understood. The best-supported cues are:

- **The geomagnetic field**, used as a map in turtles and salmon.
- **Olfaction**, used in salmon homing.
- **Celestial and light cues**, which work near the surface.
- **Sound**, used by larval fish orienting to reefs.

**The gap.** Most work asks whether an animal *responds* to a cue. Few studies ask the reverse: how much navigational information does each environmental field actually contain, given its spatial structure, its variability, and the sensing limits of the animal? Without that, we cannot tell which cues *could* support a map, which only a compass or beacon, and which nothing at all.

**Why now.** Global, depth-resolved ocean data have become broadly available: climatologies (WOA23), daily ocean reanalyses at about 8 km, satellite fields at about 1 km, and magnetic and bathymetric grids. This makes it possible to answer that question quantitatively, for the whole ocean.

**Human relevance.** Underwater vehicles and submarines cannot use GPS. They navigate by matching sensed bathymetry, gravity or magnetic anomalies to maps, which is the same inverse problem. Traditional wayfinders, such as Polynesian navigators reading swell, used ocean structure directly. A cue-by-cue information budget of the ocean serves both fields.

*Note: the literature above is from memory and still needs citing.*

## Core questions

The three navigation questions are one problem at increasing difficulty. Each needs more knowledge and more cue structure than the one before.

| Question | What the animal must know | What the cue must offer | Scored by |
| --- | --- | --- | --- |
| **Am I there yet?** | Only the target's cue signature | A signature at the target unlike anywhere nearby | Detection: hits vs false alarms |
| **Where should I go?** | The target's signature plus local gradients | Gradients that point toward the target | Fraction of starts that reach the target by following cues |
| **Where am I?** | A map of the whole region | A unique cue combination at every place | Localisation error (km) |

The answer to each question is a curve, not a yes/no: it depends on the precision required. Basin-scale migration needs hundreds of km, regional targeting tens of km, and homing a few km. The ordering may itself be a finding. The ocean may be a good beacon but a poor map, which would fit animals that home without an obvious global map.

## Specific aims

1. **Build a common framework** for scoring any cue on the three navigation questions. Cues are mapped fields with explicit noise, tasks have defined scores, and the same evaluation runs for every model.
2. **Measure the information in water properties.** Score temperature, salinity, oxygen and nutrients from WOA23, alone and combined, by depth and month. Compare them against the floor, the ceiling and the geomagnetic field.
   - *Working hypothesis:* water properties support "am I there yet" and coarse localisation well, but not fine localisation.
3. **Find the scale at which the ocean is navigable.** Repeat the analysis on fine-resolution, time-varying fields, and test whether added detail adds signal faster than it adds noise (eddies, weather, interannual change).
4. **Test map stability.** Ask whether cue signatures, especially those of known destinations, stay stable over decades, as an inherited map would require.
5. **Add features and strategies.** Include discrete features (seamounts, fronts, shelf breaks) and simulated navigation strategies, and apply them to real migrations (eel, salmon, turtle, tuna).

## Conceptual framework

One framework with interchangeable parts replaces many separate projects. A model is a choice of cue layers, noise, navigator and scale; a simulated navigator runs it; and the result is scored on the three questions.

![Framework: cue layers, noise, navigator and scale feed a simulated navigator, scored on three questions against baselines](framework.png)

Each paper fixes most parts and varies one or two. Adding a cue adds a layer; the evaluation stays the same, so results stay comparable across the whole project.

## Cue library and data sources

The library grows tier by tier. The first three tiers are tractable now; the last is mostly material for discussion. Fine resolution is mostly surface-only, so fine scale at depth will rely on ocean models, validated against Argo floats. Resolutions and depth ranges below are approximate and from memory, to be checked against each product's documentation.

| Tier | Cue | Source | Resolution | Depth coverage |
| --- | --- | --- | --- | --- |
| Water properties | T, S, O₂, nutrients | WOA23 climatology | 1° (T/S also 0.25°) | T/S monthly to 1500 m, annual to 5500 m; nutrients monthly to 800 m |
| Water properties | T, S, currents | Ocean reanalysis (e.g. GLORYS12) | ~8 km, daily, 1993–present | Full depth, model-based |
| Water properties | O₂, nutrients, pH | Copernicus biogeochemistry | ~25 km | Full depth, model-based |
| Water properties | T, S profiles | Argo floats | Scattered points | 0–2000 m (Deep Argo to 6000 m) |
| Water properties | SST, salinity, chlorophyll | Satellites | 0.3–40 km, daily | Surface only |
| Geophysical | Main magnetic field | IGRF / WMM | Smooth global model | Computable at any depth |
| Geophysical | Crustal magnetic anomalies | EMAG2 | ~4 km | Computable at any depth (stronger near the seafloor) |
| Geophysical | Bathymetry, seafloor features | GEBCO, seamount and geomorphology catalogues | ~0.5 km | 2D; gives depth and height above the seafloor |
| Celestial | Sun position, day length, polarisation | Computed exactly | Exact | Fades with depth; light attenuation from satellite water clarity |
| Dynamic | Tides: sea-level (pressure) amplitude and phase, tidal currents | Global tide models (TPXO9-atlas, FES2022) | 1/30° (~3 km) grids; FES2022's native mesh is finer on shelves and coasts | 2D; felt as pressure at any depth, tidal currents strongest on shelves |
| Dynamic | Fronts, eddies | Front atlases, eddy trajectory atlas | ~5–25 km | Mostly surface-derived |
| Dynamic | Waves, swell | Wave models | ~25–50 km | Surface, felt to ~100 m |
| Chemical and biological | Odour plumes, soundscapes, reefs | Reef maps; little else | Sparse | Sparse |

**Fields and features.** On land, navigators use both gradients and landmarks. In the sea, landmarks include seamounts, canyons, shelf breaks and magnetic stripes (fixed), persistent fronts and upwelling zones (anchored but variable), clines and oxygen minimum zones (vertical), and eddies (drifting). Most features are sharp structure inside a field, so they can be extracted algorithmically from the cue layers.

**Tides.** Tides are predictable from astronomy, so their amplitude and phase are fixed properties of each place: a stable map cue, unlike eddies. A fish resting on the seabed feels them as a location-specific pressure oscillation, which is how Pedersen et al. (2008) located tagged cod. Comparing tide timing with the sun or an internal clock gives position much as a chronometer gives longitude. Fish also ride tidal currents to migrate (selective tidal stream transport). The cue is likely strong on continental shelves and weak in the open ocean, where tides are under ~1 m and spatially smooth. GLORYS12 is reported to exclude tides (stated in a study using it; not yet confirmed in the official documentation), so tidal fields come from separate tide models. FES2022 provides tidal heights freely; its tidal currents are distributed only on request, for scientific use. Suits a "bottom-dwelling fish on the shelf" scenario (paper 3 or a shelf case study) rather than paper 1.

## Approach and evaluation

Every model is scored by simulating a navigator. Place it at a known location, give it the cue values there plus realistic noise, let it infer its location (or its heading) from the map, and measure the error. Repeat this across the ocean and summarise.

**Progression of models.** Cues are added one at a time:

1. No cues (the floor)
2. T
3. T + S
4. T + S + O₂
5. Nutrients added (a "water-mass odour" proxy)
6. Geomagnetic field, then bathymetry and features

Each step is scored by its gain over the previous one, and each cue also by the loss when it is left out, because correlated cues (T, S, O₂) can look redundant depending on the order they are added.

**Statistics.**

- **Localisation error:** the great-circle distance from the truth to the best guess. Reported as the area-weighted fraction of the ocean with error below D, for D from about 10 to 5000 km, with the median error as the headline number.
- **Information:** mutual information between location and cues, in bits. It is scale-free and makes the gain from each cue directly comparable.
- **Error maps:** a map of the error at each location, showing *where* cues work as well as how well.

**Noise is an axis, not a setting.** The tolerance on each cue is the larger of the animal's sensing threshold and the natural variability (WOA's per-cell standard deviation, or day-to-day spread in reanalyses). Thresholds are poorly known, so each model is scored across a sweep of noise levels.

**Baselines.** The floor is a random guess with no cues. The ceiling is the same cues without noise. The reference is the geomagnetic field.

**Stricter test.** Build the map from the long-term climatology, but draw the navigator's observations from a single decade (WOA decadal T/S) or a single day (reanalysis). The navigator then faces a real ocean state that differs from its map.

**Separate experiments, not mixed into the cue progression:**

- Point vs vertical profile vs track
- Month known vs unknown
- Full map vs knowledge of the target only

**What the navigator knows.** Every navigator holds some map: in the model, the field it compares its readings against (e.g. the WOA climatology). The variants differ in how much of that map it holds. Even a full map is long-term, while the navigator senses the actual ocean on that day, so the mismatch is part of the noise.

| Navigator knows | How it works in the model | Questions it can answer | Biological analogue |
| --- | --- | --- | --- |
| Full map: cue values everywhere | Compare the reading with every cell and get a posterior over location (the ideal observer) | All three, including "where am I" | Learned or inherited world map; an upper bound |
| Target only: just home's signature | Compare the reading with one stored value. Am I there yet: is the difference within the noise? Where to go: sample while moving and head toward a smaller mismatch | Am I there yet; where to go (locally) | Imprinting: salmon on natal-stream odour, turtles on their natal beach's magnetic signature |
| Visited places only | The map covers only cells along past routes | Mostly retracing a route | Learned migration routes |
| No map: a fixed rule ("go warmer") | No comparison; follow the gradient of one cue | Where to go, if the rule happens to fit | Simple taxis |

## Method and data design

**The backbone is a Bayesian ideal observer**, not a machine-learning model. For a cue reading at a true location, we compute how likely that reading is in every map cell, normalise into a posterior ("where I might be"), and read off error, spread and bits. It measures the information in the field itself: an upper bound on any navigator, animal or machine, with no training and every result traceable to the map plus the noise assumption.

**Why an ideal observer.** The ideal observer is a benchmark, not a model of the animal: it asks what the best possible navigator could do with a cue, so it measures the cue rather than the brain. The approach is standard across fields, under different names. Each audience will recognise it as its own:

| Field | Name used there | Example |
| --- | --- | --- |
| Perception science | Ideal observer analysis | Geisler (2003, 2011); humans combine visual and touch cues near the Bayesian optimum (Ernst & Banks 2002) |
| Neuroscience | Bayesian decoding | Decoding a rat's position from place cells (Zhang et al. 1998); positional information in bits in fly embryos (Dubuis et al. 2013) |
| Animal navigation | Optimal cue integration | Desert ants weight path integration and views by reliability (Wystrach, Mangan & Webb 2015) |
| Fish ecology | Geolocation by hidden Markov model | Cod located from tag depth records matched to tidal maps (Pedersen et al. 2008); sharks located by matching tag temperature–depth profiles to ocean products (Braun et al. 2018) |
| Engineering | Bayesian map matching, particle filters | Terrain- and magnetic-anomaly-aided navigation (see novelty check) |

Fish tag geolocation is the closest precedent: it uses the same calculation to locate fish from what their tags sensed. We turn the question around and ask whether the fish could do it. Published tag records along known tracks also give a way to check our noise model against what fish actually experience.

*References:* [Geisler 2011, Contributions of ideal observer theory to vision research, Vision Res.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3062724) · [Ernst & Banks 2002, Nature](https://doi.org/10.1038/415429a) · [Zhang et al. 1998, J. Neurophysiol.](https://pubmed.ncbi.nlm.nih.gov/9463459/) · [Dubuis et al. 2013, Positional information, in bits, PNAS](https://pmc.ncbi.nlm.nih.gov/articles/PMC3799327) · [Wystrach, Mangan & Webb 2015, Optimal cue integration in ants, Proc. R. Soc. B](https://pmc.ncbi.nlm.nih.gov/articles/PMC4614770) · [Pedersen et al. 2008, Geolocation of North Sea cod using hidden Markov models, Can. J. Fish. Aquat. Sci.](https://openpolar.no/Record/crcansciencepubl:10.1139%2Ff08-144) · [Braun, Galuardi & Thorrold 2018, HMMoce, Methods Ecol. Evol.](https://repository.library.noaa.gov/view/noaa/63027)

| Method | Role | Used for |
| --- | --- | --- |
| Ideal observer (exact Bayesian decoding) | Main result | Localisation error, bits, target detection |
| Gradients and Fisher information (Cramér–Rao bound) | Fast analytic check; local precision only | Navigability maps, "where are cues steep enough" |
| Simulation | What cannot be computed in one step | Realistic noise (actual decades and days); guidance by simulated navigators, later with ocean currents (particle tracking) |
| Machine learning | Lower bound where exact likelihoods are intractable | Vertical profiles and tracks; information estimates in many dimensions. Requires splitting train/test by region, because neighbouring cells are correlated |

**Map versus observation.** The map is what the animal knows: smooth and long-term. The observation is what it senses: instantaneous and local. Their mismatch is the noise. Each data choice below belongs to one side.

| Choice | Map (what is known) | Observation (what is sensed) | Stability |
| --- | --- | --- | --- |
| Time span | Long-term climatology (WOA23 all-decade mean, or the 1991–2020 normal for T/S) | ~30 years of daily states (reanalysis, 1993–present) | WOA23 decadal T/S, 1955–2022 (7 periods) |
| Time resolution | Monthly; "month known" vs "month unknown" as an experiment | Daily; tides and diel cycles count as noise | Decades |
| Horizontal resolution | 1° (paper 1); 0.25° T/S as a sensitivity test | ~8 km reanalysis (paper 2) | 1° / 0.25° |
| Vertical | WOA standard levels, grouped into behavioural depth zones: 0–50 m, epipelagic to 200 m, mesopelagic 200–1000 m; full profiles for diving animals | Same | Same |

**Resolution limits the claims.** A 1° grid (~110 km) cannot support conclusions below about 100 km. WOA's analysis smooths over a radius of a few hundred km, more where data are sparse, so paper 1 addresses basin and regional scales only.

**Biological time scales.** A learned map must hold for a lifetime (salmon 2–5 years, eels and turtles decades). An inherited map must hold across generations.

**Reanalyses.** A reanalysis reconstructs the past ocean day by day by running a physics model that is continuously corrected with all available observations (satellites, Argo, ships). It gives gap-free 3D fields at fine resolution, including fronts, eddies and currents. Where observations are sparse, especially at depth, it reflects the model more than measurements, so results are checked against Argo profiles. We download existing products rather than produce one:

- **GLORYS12** (Copernicus Marine Service): ~8 km, daily, 1993–present. T, S, currents. Free with registration.
- **Copernicus biogeochemistry reanalysis**: ~25 km. O₂, nutrients, pH.
- Alternatives: HYCOM (similar resolution), ECCO (coarser, but conserves physical budgets exactly).

The full daily global product is many terabytes, so we download only server-side subsets (variable, depth, region, dates, time step) with the `copernicusmarine` Python tool. For example, T/S at 0–800 m, weekly, for a few years is on the order of tens of GB. Monthly means suffice where only the map is needed.

**For paper 1:** map = WOA23 monthly climatology at 1°, 0–800 m (T/S/O₂ to 1500 m if needed); noise = WOA per-cell standard deviation combined with the sensing-threshold sweep; sensitivity check = 0.25° T/S; claims limited to ~100 km and coarser. Compute is easy at 1°. At 0.25° (~650k ocean cells per level), each cell is compared only with cells inside the noise tolerance, not with every cell.

## Roadmap and planned papers

The papers follow the aims, each fixing most of the framework and varying one or two parts. The order and scope are a first sketch.

1. **What information does the ocean offer a navigator?** The framework, plus static fields (WOA23 water properties, geomagnetic field, bathymetry), scored on all three questions across scales and depths. Uses data we already have.
2. **The scale of a navigable ocean.** Fine-resolution, time-varying fields: does detail add signal faster than variability destroys it? Includes map stability over decades.
3. **Landmarks in the sea.** Discrete features (seamounts, fronts, shelf breaks, magnetic stripes) versus smooth fields, and stable but subtle cues versus salient but moving ones.
4. **Strategies on real migrations.** Simulated navigators (gradient following, map matching, path integration) on eel, salmon, turtle and tuna routes.
5. **Lessons for engineered navigation.** Ranking cues for GPS-free underwater vehicles, and engineering methods as candidate animal strategies.

**Current state.** The WOA23 monthly cube (1°, 0–800 m) and a 10-type water-mass clustering already exist. Adding per-cell standard deviations is the first data step for paper 1.

## Risks, limitations and open questions

**Risks and how we handle them:**

- **Sensing thresholds are poorly known.** We report results across a sweep of thresholds instead of committing to one value.
- **Climatologies underestimate what animals experience.** We use WOA standard deviations, decadal fields and daily reanalyses as realistic noise.
- **Internal tides are missing from all our data.** Waves inside the ocean at tidal frequency move isotherms up and down by tens of metres, so a fish at fixed depth sees temperature oscillate. Neither climatologies nor reanalyses contain them; we treat them as part of the noise.
- **1° data hides fronts.** Fine-scale products (Aim 3) test whether coarse results hold.
- **Model data at depth is weakly constrained by observations.** We validate against Argo profiles.
- **Some cues have no maps** (odour, soundscapes). These stay as discussion, or are approximated by proxies (nutrients as "water-mass odour").
- **Scope creep.** Each paper fixes most of the framework; new cues join the library without changing the evaluation.

**Open questions:**

- [ ] What is paper 1's main claim? For example, "the ocean is a good beacon but a poor map".
- [ ] Should paper 1 use a generic navigator, or a few contrasting species (eel, salmon, tuna, a mesopelagic fish)?
- [ ] What does the navigator know: a full map, only its target, or only what it has visited?
- [ ] What does the navigator observe: a point, a vertical profile, or a track?
- [ ] Should guidance ("where should I go") be scored by reaching the target, or by how well the heading is aligned?
- [ ] Which sensing thresholds from the literature should anchor the noise sweep?

## Literature: novelty check

**The core of our project appears open.** We found no study that treats ocean water properties (T, S, O₂, nutrients, by depth and month) as a positional map, quantifies them in km or bits, or compares cue sets against the geomagnetic field. Nor did we find any that scores localisation, target detection and gradient guidance together. What *has* been done is the same kind of analysis for single fields, mainly the magnetic field, and the methods are directly reusable.

**Closest competitors** (what they did, and how we differ):

| Paper | What it does | How we differ |
| --- | --- | --- |
| Boström, Åkesson & Alerstam 2012, *Ecography* | Global map of where magnetic intensity and inclination isolines cross at usable angles; ambiguous zones | Magnetism only; geometry, not noise-based error |
| Komolkin et al. 2017, *J. R. Soc. Interface* | Turns sensor and field noise into localisation error in km (tens of km) | Magnetism only, Europe only |
| Gill & Taylor 2024, *Bioinspir. Biomim.* | Simulated agent steering by magnetic signatures; regional reliability maps | Magnetism only; one task |
| Endres et al. 2016, *Front. Behav. Neurosci.* | Turtle island-finding with magnetic cues plus odour plumes | Multi-cue but local; no water-property map |
| Nussbaumer et al., *Methods Ecol. Evol.* | Geolocation by matching magnetic readings to a field model | Same inverse method, applied to animal tags |

**Methods to borrow:**

- **Positional information in bits:** Tkačik et al. 2015 (morphogenesis) give the formal framework for information and positional error from noisy readouts. It ports directly from embryo to ocean.
- **Analytic error bounds:** engineering work on magnetic-anomaly navigation computes Cramér–Rao bound maps (Gupta et al. 2024), an analytic counterpart to our simulated error.
- **Map suitability:** gravity-aided navigation uses entropy-based suitability maps (Chen et al. 2024).
- **Target detection:** the "catchment areas" of Zeil et al. 2003 (insect visual homing) are a template for our "am I there yet" radius.
- **Map stability:** Wynn et al. 2022 track how magnetic isolines drift over time. We can do the same for T/S signatures, a hydrographic counterpart to magnetic secular variation that nobody has done.

**Reading list:**

*Magnetic maps: uniqueness, accuracy, stability*

- Boström, Åkesson & Alerstam (2012), Where on earth can animals use a geomagnetic bi-coordinate map for navigation?, *Ecography* — [doi](https://doi.org/10.1111/j.1600-0587.2012.07507.x)
- Komolkin et al. (2017), Theoretically possible spatial accuracy of geomagnetic maps used by migrating animals, *J. R. Soc. Interface* — [PubMed](https://pubmed.ncbi.nlm.nih.gov/28330984/)
- Wynn et al. (2022), How might magnetic secular variation impact avian philopatry?, *J. Comp. Physiol. A* — [doi](https://doi.org/10.1007/s00359-021-01533-y)
- Lohmann et al. (2022), magnetic maps in animals (review), *J. Comp. Physiol. A* — [doi](https://doi.org/10.1007/s00359-021-01529-8)
- Gill & Taylor (2024), Navigation by magnetic signatures in a realistic model of Earth's magnetic field, *Bioinspir. Biomim.* — [doi](https://doi.org/10.1088/1748-3190/ad3120)
- Herma, Cardin & Vassilev (2026), Gradient flow of magnetic inclination and intensity as a GPS-free guidance mechanism, arXiv preprint — [arXiv](https://arxiv.org/pdf/2610.36812)
- Nussbaumer et al., Geolocation with a magnetic sensor, *Methods Ecol. Evol.* (year unconfirmed) — [doi](https://doi.org/10.1111/2041-210x.70355)

*Gradient maps and other cue maps*

- Postlethwaite & Walker (2011), A geometric model for initial orientation errors in pigeon navigation, *J. Theor. Biol.* — [link](https://researchspace.auckland.ac.nz/handle/2292/8379)
- Wallraff & Andreae (2000), Spatial gradients in ratios of atmospheric trace gases, *Tellus B* — [doi](https://doi.org/10.3402/tellusb.v52i4.17084)
- Zannoni et al. (2020), Identifying volatile organic compounds used for olfactory navigation by homing pigeons, *Sci. Rep.* — [link](https://www.nature.com/articles/s41598-020-72525-2)
- Zeil, Hofmann & Chahl (2003), Catchment areas of panoramic snapshots in outdoor scenes, *JOSA A* — [link](https://openresearch-repository.anu.edu.au/items/cca8bfa5-eaf3-4fc3-883c-250bba029bc4)
- Tkačik et al. (2015), Positional information, positional error, and readout precision in morphogenesis, *Genetics* — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC4286692)

*Simulated marine navigators and natal homing*

- Putman et al. (2012), Simulating transoceanic migrations of young loggerhead sea turtles, *J. Exp. Biol.* — [link](https://tethys.pnnl.gov/publications/simulating-transoceanic-migrations-young-loggerhead-sea-turtles-merging-magnetic)
- Putman et al. (2015), Magnetic navigation behavior and the oceanic ecology of young loggerhead sea turtles, *J. Exp. Biol.* — [doi](https://doi.org/10.1242/jeb.109975)
- Endres et al. (2016), Multi-modal homing in sea turtles: geomagnetic and chemical cues in island-finding, *Front. Behav. Neurosci.* — [doi](https://doi.org/10.3389/fnbeh.2016.00019)
- Naisbett-Jones et al. (2017), A magnetic map leads juvenile European eels to the Gulf Stream, *Curr. Biol.* — [doi](https://doi.org/10.1016/j.cub.2017.03.015)
- Putman et al. (2013), Evidence for geomagnetic imprinting as a homing mechanism in Pacific salmon, *Curr. Biol.* (SST was the only non-magnetic factor linked to route choice) — [doi](https://doi.org/10.1016/j.cub.2012.12.041)
- Brothers & Lohmann (2015), Geomagnetic imprinting and magnetic navigation in natal homing of sea turtles, *Curr. Biol.* — [lab page](https://lohmannlab.web.unc.edu/geomagnetic-imprinting/)
- Lohmann & Lohmann (2019), There and back again: natal homing by magnetic navigation in sea turtles and salmon, *J. Exp. Biol.* — [PubMed](https://www.pubmed.gov/30728225/)
- Bracis (2010), salmon homing individual-based models, thesis, Univ. Washington — [PDF](https://www.cbr.washington.edu/sites/default/files/papers/BracisThesis.pdf)

*Engineering: navigability of geophysical maps*

- Gupta et al. (2024), Lower bounds on magnetic navigation performance as a function of anomaly map quality, DASC — [link](https://pub.sandboxaq.com/publications/lower-bounds-on-magnetic-navigation-performance-as-a-function-of-magnetic-anomaly-map-quality)
- Salavasidis et al. (2021), Terrain-aided navigation for long-range AUVs in dynamic under-mapped environments, *J. Field Robot.* — [link](https://eprints.soton.ac.uk/445766)
- Chen et al. (2024), gravity-matching area selection by information entropy, *Remote Sensing* — [link](https://mdpi.com/2072-4292/16/12/2202)

*Caveats: most entries were checked from abstracts, not full texts. Still to do: forward-citation checks on Boström 2012 and Komolkin 2017 (who cites them), and searches on seabird odour maps and non-English gravity-navigation work.*

## Literature: sensing thresholds

Temperature is the only cue with direct, repeated threshold measurements in fish (about 0.03–0.1 °C). Oxygen has avoidance thresholds but no evidence of fine gradient sensing. Pressure is well supported qualitatively but has few verified numbers. **Salinity and magnetic discrimination thresholds are essentially unknown**, so their noise ranges are modelling assumptions and must be presented as such.

| Cue | Best evidence | Suggested sweep (low / central / high) | Confidence |
| --- | --- | --- | --- |
| Temperature | Conditioned responses to 0.03–0.1 °C warming in marine teleosts (Bull 1936); 0.03–0.25 °C across species (Murray 1971, via secondary source) | 0.03 / 0.1 / 0.5 °C | Moderate: old conditioning studies, consistent |
| Salinity | Only coarse preference tests: glass eels choose fresh over 18‰ and 36‰ but don't distinguish the two (Tosi et al. 1989); salmon smolt preference work (Stich et al. 2015, unverified) | 0.1 / 0.5 / 2 psu | Low: assumption |
| Dissolved O₂ | Gill oxygen sensors exist (Jonz et al. 2004); avoidance of hypoxia at about 2–6 mg/L, species-dependent (Davis 1975 review); cod avoid below about 30% saturation | 5 / 20 / 50 µmol/kg, or a binary hypoxia cue | Moderate for avoidance; none for gradient sensing |
| Pressure / depth | Teleosts sense the size and sign of pressure changes through the swim bladder but not absolute pressure (Holbrook & Burt de Perera 2011); dogfish vestibular cells respond to pressure (Fraser & Shelmerdine 2002) | 0.1 / 1 / 10 m (relative change) | Low–moderate: the often-quoted "0.5%" figure is unverified |
| Magnetic field | Map responses to simulated displacements of hundreds of km in turtles, salmon, eels and sharks (Lohmann 2004; Putman 2011, 2014; Naisbett-Jones 2017; Keller 2021); no published discrimination threshold; theoretical receptor limit about 10 nT | Intensity 10 / 100 / 1000 nT; inclination 0.05 / 0.5 / 2° | Low: displacement studies give only an upper bound |
| "Odour" (nutrient proxy) | Salmon imprint on single amino acids (Yamamoto et al. 2010); WOA nutrients are not odorants | 1 / 5 / 20% relative difference | Notional |

**Implication for the model.** Because thresholds are this uncertain, results should be reported across the sweep, and the comparison with the magnetic field must use the same assumption-driven ranges. One useful by-product: the model can state which threshold each cue would *need* for a given localisation precision. That is a testable prediction for sensory biologists.

**Key references** (verified to exist; several full texts were paywalled, so some values are from abstracts or citing papers):

- Bull (1936), Temperature perception in teleosts, *J. Mar. Biol. Assoc. UK* — [link](https://plymsea.ac.uk/id/eprint/911)
- Dizon et al. (1974), Skipjack tuna temperature sensing, *Comp. Biochem. Physiol.* — [PDF](https://swfsc-publications.fisheries.noaa.gov/publications/CR/1974/7407.PDF)
- Jonz, Fearon & Nurse (2004), Neuroepithelial oxygen chemoreceptors of the zebrafish gill, *J. Physiol.* — [doi](https://doi.org/10.1113/jphysiol.2004.069294)
- Petersen & Gamperl (2010), cod and hypoxia, *Physiol. Biochem. Zool.* — [doi](https://www.journals.uchicago.edu/doi/10.1086/657286)
- Davis (1975), dissolved oxygen requirements of fish (review) — [PDF](https://www.ezview.wa.gov/Portals/_1962/Documents/SSRSAG/Davis%201975.pdf)
- Holbrook & Burt de Perera (2011), Can fish use hydrostatic pressure to determine depth?, *Fish and Fisheries* — [doi](https://doi.org/10.1111/j.1467-2979.2010.00399.x)
- Fraser & Shelmerdine (2002), Dogfish hair cells sense hydrostatic pressure, *Nature* — [doi](https://doi.org/10.1038/415495a)
- Lohmann & Lohmann (1996), Detection of magnetic field intensity by sea turtles, *Nature* — [link](https://www.nature.com/articles/380059a0.pdf)
- Lohmann et al. (2004), Geomagnetic map used in sea-turtle navigation, *Nature* — [doi](https://doi.org/10.1038/428909a)
- Putman et al. (2011), Longitude perception and bicoordinate magnetic maps in sea turtles, *Curr. Biol.* — [doi](https://doi.org/10.1016/j.cub.2011.01.057)
- Putman et al. (2014), An inherited magnetic map guides ocean navigation in juvenile Pacific salmon, *Curr. Biol.* — [link](https://tethys.pnnl.gov/publications/inherited-magnetic-map-guides-ocean-navigation-juvenile-pacific-salmon)
- Naisbett-Jones et al. (2017), magnetic map in European eels, *Curr. Biol.* — [data](https://doi.org/10.17035/d.2017.0033096803)
- Keller et al. (2021), Map-like use of Earth's magnetic field in sharks, *Curr. Biol.* — [doi](https://doi.org/10.1016/j.cub.2021.03.103)
- Walker et al. (1997), Structure and function of the vertebrate magnetic sense, *Nature* — [doi](https://doi.org/10.1038/37057)
- Formicki et al. (2019), Magnetoreception in fish, *J. Fish Biol.* — [doi](https://doi.org/10.1111/jfb.13998)
- Yamamoto et al. (2010), Olfactory imprinting on amino acids in sockeye salmon, *PLoS ONE* — [link](https://pmc.ncbi.nlm.nih.gov/articles/PMC2799659/)
