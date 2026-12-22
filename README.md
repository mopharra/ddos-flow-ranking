# When repeated flows change the ranking of DDoS detectors across network benchmarks

Research code for the manuscript by **Mohammad Nemati Mofarrah** and **[Sara Kamali](https://github.com/kamalisa191)**.

How much does a detector's rank depend on seeing the same five-feature input many times? We compare fixed predictions from classifiers trained independently on CICIDS2017 and CSE-CIC-IDS2018. We vary the weight of each observed flow and renormalize within each recorded label to keep the original attack mix.

## Main finding

A positive gap favors the 2018-trained classifier. Each value is a difference in balanced accuracy, measured in percentage points, for the nine-nearest-neighbor models.

| Test set | Flows | Equal flow weights | Adjusted weights |
|---|---:|---:|---:|
| A · CICDDoS2019, 03-11 | 916,859 | +24.91 | −5.34 |
| B · CICDDoS2019, 01-12 | 1,953,286 | +29.51 | −3.85 |
| C · InSDN | 190,366 | −2.87 | −0.59 |

The reversal occurred in A and B only. The adjusted resampling interval in A included zero. On InSDN the two nearest-neighbor models detected zero and one attack flow respectively out of 121,942. A higher rank alone does not establish that a detector is usable.

![Balanced accuracy gap over the frequency exponent](ranking.png)

## Reproduce the analysis

Use Python 3.12 in a fresh environment. Run the following from the repository root.

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

The analysis uses the six grouped prediction tables included here. It regenerates the figures, checks seven numerical outputs against the saved tables in files prefixed with `expected_`, and verifies the sums of per-label contributions. Successful completion prints `All label sums match`.

- [Reproduction notes](REPRODUCIBILITY.txt) explain the table schema and optional fitting steps.
- [Stress tests](stress.py) remove the most frequent inputs or all mixed-label inputs.
- [Contributions](contributions.py) separates the change in the gap by traffic label.
- [External test](analyse_C.py) applies the [documented plan](protocol_C.txt) to InSDN.
- [Optional refitting](refit.py) requires prepared arrays that are excluded from this repository. The primary checks run without them.

## Data provenance

- [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) and [CSE-CIC-IDS2018](https://registry.opendata.aws/cse-cic-ids2018/) provided training records.
- [CICDDoS2019](https://www.unb.ca/cic/datasets/ddos-2019.html) provided targets A and B via the [CSV mirror](https://huggingface.co/datasets/baalajimaestro/CICDDoS2019).
- [InSDN](https://doi.org/10.1109/ACCESS.2020.3022633) provided the external test via the [InSDN mirror](https://www.kaggle.com/datasets/badcodebuilder/insdn-dataset).

The repository contains grouped predictions and counts. Raw captures, training arrays and correspondence are excluded. Source datasets remain subject to their respective terms.


## Dataset references

- CICIDS2017 — Sharafaldin I, Habibi Lashkari A, Ghorbani AA. [Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization](https://doi.org/10.5220/0006639801080116). ICISSP, 2018.
- CSE-CIC-IDS2018 — Communications Security Establishment and Canadian Institute for Cybersecurity. [CSE-CIC-IDS2018 on AWS](https://registry.opendata.aws/cse-cic-ids2018/), 2018.
- CICDDoS2019 — Sharafaldin I, Habibi Lashkari A, Hakak S, Ghorbani AA. [Developing Realistic Distributed Denial of Service (DDoS) Attack Dataset and Taxonomy](https://doi.org/10.1109/CCST.2019.8888419). IEEE ICCST, 2019.
- InSDN — Elsayed MS, Le-Khac NA, Jurcut AD. [InSDN: A Novel SDN Intrusion Dataset](https://doi.org/10.1109/ACCESS.2020.3022633). IEEE Access, 2020.
