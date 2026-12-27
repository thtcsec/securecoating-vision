# SecureCoating-Vision

AI-assisted battery electrode inspection, defect detection, and traceable quality decisions.

[中文说明](README_CN.md)

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white">
  <img alt="ONNX" src="https://img.shields.io/badge/ONNX-Runtime-005CED?logo=onnx&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-AGPL--3.0-blue">
</p>

Registered title: SecureCoating-Vision: Evidence-Gated Multimodal AI for Battery Electrode Inspection and Traceable Quality Decisions  
Evidence-Gated Multimodal Inspection for Battery Electrode Manufacturing

## Excellence Award 2026

**2026 Global AI + Materials Innovation Application Competition**  
Track 4: AI + Materials Testing and Characterization

### Competition Organizers

Organizers listed in the [official contest record](https://mselab.tsinghua.edu.cn/competitions/contest/1):

<p align="center">
  <img src="docs/images/organizers/tsinghua-mse.png"
       height="72" alt="Tsinghua University MSE">
  &nbsp;&nbsp;
  <img src="docs/images/organizers/peking-university.jpg"
       height="72" alt="Peking University">
</p>

- Tsinghua University School of Materials Science and Engineering
- Peking University School of Materials Science and Engineering

<p align="center">
Beihang University · Beijing Institute of Technology · University of Science and Technology Beijing<br>
Tsinghua Weiyang, Weixian, Wuqiong, and Ziqiang Colleges
</p>

Institutional logos identify the competition organizers only and do not imply sponsorship, endorsement, affiliation, or partnership with this project.

![Excellence Award announcement, Group 02](docs/images/excellence-award-display.jpg)

The project received the Excellence Award (优秀奖), Group 02. Team 71: Trinh Hoang Tu, HUFLIT.

Original evidence: [`excellence-award.jpg`](excellence-award.jpg). Sources: [Tsinghua closing report](https://www.tsinghua.edu.cn/info/1177/128554.htm), [HUFLIT announcement](https://huflit.edu.vn/en/tin-tuc/huflit-student-wins-ai-award-at-tsinghua-university/). Later maintenance is separate from this result.

## Demo

![Optical inspection replay](reports/defense_gifs/rgb_hold_replay.gif)

The dashboard reads one API snapshot and shows the image, published evidence, and a gated PASS, REJECT, or HOLD decision.

## What the project does

A hash-pinned RGB detector runs first. The evidence gate then checks readiness, calibration, traceability, and PLC acknowledgement. Any missing or conflicting evidence produces HOLD. Thermal and profilometry channels are simulated. The LIBAD adapter is for validation only and is not paper-comparable.

## Architecture

```text
image -> RGB detector -> evidence gate -> trace record -> PLC ACK
```

See [docs/system_architecture.md](docs/system_architecture.md).

## Evaluation results

Public CoatingVision image-disjoint test split: precision 0.645, recall 0.642, mAP50 0.634, mAP50-95 0.354. Not factory roll-disjoint. [reports/coatingvision_real_test_metrics.json](reports/coatingvision_real_test_metrics.json)

## Quick start

```powershell
docker compose up --build -d
```

Open `http://127.0.0.1:8501`. Local development API:

```powershell
$env:SECURECOATING_ENV = "development"
$env:SECURECOATING_ALLOW_UNAUTHENTICATED_DEMO = "true"
$env:SECURECOATING_ENABLE_SENSOR_SIMULATION = "true"
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Keep development mode on a trusted workstation. Production settings: [SECURITY.md](SECURITY.md).

## Project limitations

Research prototype only. Not factory-qualified. No safety-rated E-stop. No vendor PLC hardware-in-the-loop certificate.

## Snapshots

- Published release: [v2.2.0](https://github.com/thtcsec/securecoating-vision/releases/tag/v2.2.0).
- Original submission commit `a32efd48dc83` (2026-09-18) is no longer in rewritten public history.
- Public tag [`competition-2026-reconstructed`](https://github.com/thtcsec/securecoating-vision/releases/tag/competition-2026-reconstructed) marks reconstructed, redacted commit `7f9a5b0`. It is not the original submission. Archive branch: [`archive/competition-2026`](https://github.com/thtcsec/securecoating-vision/tree/archive/competition-2026).
- [`reports/test_manifest.json`](reports/test_manifest.json) still records the 2026-09-08 snapshot at `7073fa4`.
- Local validation on 2026-12-27: 287 passed, 0 skipped. Published CI on `main`: 280 passed, 7 expected skips. See [CHANGELOG.md](CHANGELOG.md).

<!-- TEST_MANIFEST:START -->
Historical software record: [reports/test_manifest.json](reports/test_manifest.json). Local compute provenance: [reports/local_compute_environment.json](reports/local_compute_environment.json). These files do not prove factory performance or production qualification.
<!-- TEST_MANIFEST:END -->

## Acknowledgements and license

Thanks to the organizers, Prof. Kris Singh for advisory guidance, and the CoatingVision, Ultralytics, and LIBAD authors. License: [AGPL-3.0](LICENSE). Notices: [NOTICE.md](NOTICE.md).
