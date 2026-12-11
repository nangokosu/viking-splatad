# Reproducible SplatAD image

`Dockerfile.splatad` builds the full training/rendering environment: CUDA 11.8, torch 2.0.1, tiny-cuda-nn,
neurad-studio with the `OUSTER_OS0_32` patch (T28), splatad/gsplat kernels compiled ahead of time, and this repo
installed editable with the `viking-data` dataparser (T27) registered. Every upstream source is pinned: base image
by digest, git repos by full SHA, pip by `constraints.txt`. The build finishes by running this repo's CPU test suite.

## Build (any x86_64 Docker host)

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.splatad \
    --build-arg CUDA_ARCHITECTURES="86" \
    -t viking-splatad:cu118 .
```

`CUDA_ARCHITECTURES` is a semicolon-separated list of GPU compute capabilities, each written without its dot
(8.6 becomes 86). The kernels (tiny-cuda-nn, splatad/gsplat, neurad-studio) are compiled for exactly this list, so
include the capability of the GPU you will train on (`nvidia-smi --query-gpu=name,compute_cap --format=csv`). The
paper's runs used an RTX A6000 (8.6). Leaving the argument out compiles for the Dockerfile default (`90;89;86;80;75`),
which builds slower and makes a larger image.

On an Apple-silicon Mac the build runs under amd64 emulation and takes hours. The image can run the tests there, but
SplatAD training needs an NVIDIA GPU.

Layer order matters for rebuild cost. `docker/constraints.txt` and the Ouster patcher files are copied **before**
the neurad-studio and splatad CUDA builds, so changing either one recompiles everything. `pyproject.toml`, `src/`,
`tests/`, `configs/` and `scripts/` are copied after, so changing them is cheap.

## Pins

`Dockerfile.splatad` is the single recipe and the source of every pin. After the first successful build the pip
versions can be frozen into `constraints.txt` so that later builds resolve to the same versions:

```bash
docker run --rm viking-splatad:cu118 \
    pip freeze --exclude-editable --exclude tinycudann > docker/constraints.txt
```

`constraints.txt` does not pin `pytest` globally: neurad-studio's `[dev]` extra pins `pytest==7.1.2` for its own
install step, while this repo's `[dev]` extra upgrades it. Only the final install step applies the
`final-step-pin` comment line.

## Run the tests

```bash
scripts/test_in_image.sh
```

It starts `viking-splatad:cu118` with the repo mounted read-only at `/workspace/viking-splatad` (the image's
`WORKDIR`) and runs the full suite. To run one test file: `scripts/test_in_image.sh python -m pytest -q tests/unit/test_run_profiles.py`.

## Train inside the image

Training needs an NVIDIA GPU, the NVIDIA container toolkit and the extracted dataset
(`data/intermediate/<session>`, see the README's "Reproduce" section). Mount the whole repo read-write so the run
writes `runs/<run_id>/` next to it, and let git accept the mounted checkout (the run records the commit SHA):

```bash
docker run --rm --gpus all --platform linux/amd64 \
  -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/workspace/viking-splatad \
  -v "$PWD":/workspace/viking-splatad -w /workspace/viking-splatad \
  viking-splatad:cu118 \
  python scripts/run_variant.py --session may_short_grass --profile may_scene_a_radar_init_loss
```

Add `--max-num-iterations 200` for a short smoke run, or `--dry-run` to print the job variables without training.
The profiles are listed in `configs/profiles.yaml`.
