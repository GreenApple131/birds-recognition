# BirdSound ID

[Українська](README.md) · **English**

[![CI](https://github.com/GreenApple131/birds-recognition/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/GreenApple131/birds-recognition/actions/workflows/ci.yml)

**A web app that listens to a recording and tells you which bird is singing, and when.** Built from scratch: the dataset, the neural network, and the service that runs it. It knows 15 species that are common in Ukraine.

![Result page: waveform, spectrogram, a bar with the species name, and a table with confidence](docs/images/result.jpg)

*The site is in Ukrainian; here it found one species, the Thrush Nightingale, with high confidence. The recording comes from the test set: the model has never heard anything by this recordist. Bjarne Verhaeghe, [XC1002285](https://xeno-canto.org/1002285), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); change: shown as a spectrogram. The image is under the same terms.*

> **Status:** the site works in full on a local machine; there is no public address yet. The [roadmap](ROADMAP.md) and the rest of the documentation are in Ukrainian.

## What it does

- **Identifies birds** in an uploaded file or a microphone recording, up to 10 minutes long. A minute of audio takes about 2 seconds to process.
- **Shows when each bird sang** on a spectrogram, where you can play any moment.
- **Draws the song in 3D,** as a landscape or as a path through timbre, pitch and loudness.
- **Takes corrections:** "that's a different species" is saved for future training.
- **Has accounts and history,** and also works without signing up.

## Results

The test set is 720 recordings by people who do not appear in the training data. Models and thresholds were chosen on a separate validation set; the chosen model was run on the test set once, at the end.

| | Own CNN, 0.4 M parameters | ResNet18, 11.2 M (on the site) |
|---|---|---|
| **macro-F1** | 0.757 | **0.883** |
| Top answer is correct | 81% | **90%** |
| Recordings of songs detected | 88% | **94%** |
| Recordings of calls detected | 56% | **79%** |
| False alarms on recordings without birds | 5.8% | **0 of 274** |

What 30 training runs showed:

- **A network pretrained on photographs beats my own** (0.889 against 0.795 on validation), but only when all its layers are fine-tuned. Training just the last layer gives 0.529.
- **Augmentation helps a model that overfits.** It raised ResNet18 from 0.889 to 0.918 and did nothing for the small network.
- **Training with added noise makes a model more robust.** When the noise is as loud as the bird, the same network loses 0.15 F1 instead of 0.30. The chosen model, which has other improvements too, loses 0.05.
- **A difference of 0.01 is not a result yet.** Changing the random seed alone moves the score that much, so the important comparisons were repeated.

For reference, [Perch 2.0](https://arxiv.org/abs/2508.04665) from Google DeepMind (trained on 1.5 M recordings) with logistic regression on top scores 0.966 on validation, against 0.915 for this model. So there is room to improve, and it lies in the model rather than the data.

More, in Ukrainian: [experiments](ml/reports/experiments.md) · [report on the chosen model](ml/reports/resnet18_avgmax_aug_overlap_seed1.md) · [how the model works, in plain words](docs/12-how-the-model-works.md)

### What the model cannot do

- **Blackbird calls:** it finds only a third of them (on validation).
- **Two birds at once:** it names both in 37% of mixtures; more often it names just one.
- **Species outside the list:** it may take them for similar ones that it knows.
- **Phone recordings** have not been tested separately. The dataset was recorded by enthusiasts, often with good microphones.

## How it works

```mermaid
flowchart TB
    browser(["Browser: HTMX"])
    api["api: FastAPI"]
    redis[("Redis: queue and events")]
    worker["worker: Celery + ONNX Runtime"]
    store[("PostgreSQL: species and times<br/>S3: audio, spectrograms, model")]

    browser -->|recording| api
    api -->|progress, SSE| browser
    api -->|task| redis
    redis --> worker
    worker --> store
    api --- store

    subgraph offline["Training, separate from the site"]
        direction TB
        data["xeno-canto: 3000 recordings, 925 recordists"] --> core["audio_core: log-mel spectrogram"]
        core --> train["PyTorch + MLflow"]
        train --> onnx["model package: ONNX + parameters"]
    end
    onnx -.->|registration| store
```

| Decision | Why |
|---|---|
| **The same code computes spectrograms for training and for the site** (`packages/audio_core`) | The model gets exactly what it was trained on. The parameters have a hash, and the worker refuses to run if it does not match |
| **All recordings by one person stay in one part of the dataset** | Otherwise the model could recognise the microphone instead of the bird, and the test score would be a lie |
| **Each species is its own yes/no question** ([ADR-0005](docs/adr/0005-multilabel-vs-multiclass.md)) | Two birds may sing at once, or none |
| **Analysis runs in a worker, through a queue** ([ADR-0004](docs/adr/0004-inference-in-worker.md)) | The site responds quickly even when the queue is long |
| **Any task can safely run twice** | Celery delivers at least once. An analysis cut off by a restart recovers by itself |
| **HTMX pages, no Node.js** ([ADR-0002](docs/adr/0002-frontend-htmx-jinja.md)) | One stack and no frontend build |

**Load:** 10 simultaneous visitors, each with a one-minute recording, wait up to 11 seconds (p95) with no errors, on two cores of a MacBook Air M2. The worker's CPU is the bottleneck ([report](reports/load_test.md)).

**Code quality:** over 600 tests (unit, integration, end-to-end) and strict typing. On every push CI builds the images, checks coverage, and rehearses a deployment and a restore from backup.

**Monitoring:** Prometheus and Grafana with a ready dashboard and 8 alerts, each with its own [runbook entry](docs/10-ops-and-deploy.md#runbook).

![Grafana dashboard: requests, queue, duration of the analysis stages](docs/images/grafana-overview.png)

## Birdsong in 3D

![A nightingale's song as a landscape: time runs along it, pitch goes into the distance, loudness is height](docs/images/nightingale-3d.jpg)
![The same song as a path: every instant is a point placed by timbre, pitch and loudness](docs/images/nightingale-trajectory.jpg)

The scene moves with the sound, and you can rotate it. It is drawn with WebGL2 and no third-party libraries. The path has no time axis, so a repeated phrase traces the same loop.

*Recording: PE Svahn, [XC213959](https://xeno-canto.org/213959), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); change: the sound is shown in 3D with the quiet background removed. The images are under the same terms.*

## What the project taught me

- **Measuring honestly is harder than training.** Without a split by recordist, a frozen test set and repeats with other random seeds, good numbers prove nothing.
- **An average hides failures.** 85% of calls are found on validation, but only a third for the blackbird. That shows up only when results are broken down by species and type of sound.
- **A model also learns what nobody planned.** Recordings without birds were louder on average, and loudness alone gave them away. So the loudness of each window is removed before it reaches the network.
- **Under load, people wait for the queue and not for the model.** With 10 visitors, processing hardly slows down; only the waiting grows.
- **A result that looks too good is a reason to check the measurement.** The first load test was perfect because its visitors did not wait for the answer.

The full notes, task by task, are in the [learning log](docs/learning-log.md) (in Ukrainian).

## Run it locally

You need [uv](https://docs.astral.sh/uv/), git, make, ffmpeg and Docker (about 8 GB of disk space).

```bash
git clone https://github.com/GreenApple131/birds-recognition.git && cd birds-recognition
uv python install 3.13
make install             # dependencies and git hooks
cp .env.example .env     # local settings
make up                  # api, worker, beat, Postgres, Redis, S3

# a stand-in model: the whole site works, but it names species at random
uv run python -m birdsound_ml.export.dummy ml/models/dummy-0.0.1
uv run python -m birdsound_ml.export.register ml/models/dummy-0.0.1 --default
```

The site is at http://localhost:8000 and the API reference at http://localhost:8000/docs.

**The real model is not in git.** To get it, download the dataset (about 8 GB with spectrograms; you need a free xeno-canto key) and train the network, which takes a little over an hour on a MacBook Air M2:

```bash
# first put XC_API_KEY into .env
uv run python -m birdsound_ml.data.download_audio   # 3000 recordings listed in the manifest
uv run python -m birdsound_ml.data.fetch_noise      # recordings without birds
uv run python -m birdsound_ml.data.feature_cache    # spectrograms
uv run python -m birdsound_ml.training.train ml/configs/train/resnet18_avgmax_aug_overlap_seed1.yaml
make model RUN=ml/runs/<id> VERSION=cnn-0.2.0 ARGS=--default
```

| Command | What it does |
|---|---|
| `make lint`, `make test` | Linters, types, unit tests |
| `make test-integration`, `make test-e2e` | Tests against the running site |
| `make up-ml` | Adds MLflow: http://localhost:5001 |
| `make up-obs` | Adds Prometheus (http://localhost:9090) and Grafana (http://localhost:3000) |
| `make down` | Stops everything and keeps the data |

## Where things are

```
apps/api, apps/web     site and API: FastAPI, templates, static files
apps/worker            analysis of recordings: Celery, ONNX Runtime
packages/audio_core    audio → spectrogram → answer, shared by training and the site
packages/db            database models and migrations
ml/                    dataset, training, evaluation, export, reports
infra/                 Docker, Terraform (AWS), monitoring, backups, deployment
docs/                  architecture, ML design, 11 decision records (ADR), plan
```

Read next, in Ukrainian: [architecture](docs/03-architecture.md) · [ML design](docs/04-ml-design.md) · [API](docs/05-api-spec.md) · [all documentation](docs/README.md).

## Data and licences

- **Code:** [MIT](LICENSE). It does not cover the photos, the images made from recordings, or [third-party libraries](apps/web/static/vendor/README.md): those keep their own licences.
- **Training data:** [xeno-canto](https://xeno-canto.org) (the author and licence of every recording are in `ml/data/manifests/recordings.parquet`), [ff1010bird](https://archive.org/details/ff1010bird), [ESC-50](https://github.com/karolpiczak/ESC-50). The recordings themselves are not in the repository.
- **Images of recordings:** CC BY-NC-SA 3.0 or 4.0. Credits are under the images here and in [figure_credits.md](ml/reports/figure_credits.md).
- **Species photos:** Wikimedia Commons; authors and licences are in [species_photos.json](apps/web/species_photos.json) and on the species pages.
- **The trained model is non-commercial:** most of the training recordings have NC licences.
