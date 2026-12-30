# OpPlugin Development Images

This directory provides the Dockerfile and build scripts for generating the build and development images of OpPlugin: the `builder` image provides a TorchNPU wheel compilation environment that includes the OpPlugin source code (excluding CANN), and the `dev` image adds the CANN runtime environment on top of the builder image.

## 1 Image Introduction

The Dockerfile uses multi-stage builds and is divided into three stages:

```Text
base        manylinux + Python symlinks + pip sources + basic system packages (curl/wget/git/libgomp...)
  └── builder   base + gcc-toolset + cmake + PyTorch CPU dependencies (torch/numpy/pyyaml)  ← compilation environment
        └── dev     builder + CANN (Toolkit + Ops + optional NNAL)  ← runtime environment
```

- **builder** (default): Used to compile the TorchNPU wheel that includes the current OpPlugin source code, excluding CANN
- **dev**: Based on builder, adds the CANN runtime environment; inherits the complete compilation toolchain and can compile and debug OpPlugin directly in the container

> The Dockerfile automatically pulls the corresponding image based on the current architecture (ARM/X86).
> The driver is not included in the image. Users need to install it on the host machine themselves. The image provides only the CANN compilation environment, and the host machine must have a matching NPU driver installed for running.
> The preinstalled PyTorch CPU version in the image defaults to the version corresponding to the v2.13.0 branch (`torch==2.13.0`). You can specify a stable version (such as `2.7.1`) through the `TORCH_VERSION` build argument. For details, see [Build Argument Reference](#build-argument-reference).

## 2 Image Build

```Shell
cd op-plugin/docker/devel
export DOCKER_BUILDKIT=1
```

### 2.1 Building with docker build

#### Build Argument Reference

| ARG | Default | Description | Applicable Stage |
|-----|--------|------|---------|
| `PY_VERSION` | `3.10` | Python version. Installs only the dependencies of the corresponding version. | all |
| `TORCH_VERSION` | `2.13.0` | PyTorch version, in `x.x.x` format (such as `2.13.0`) or a dev version (such as `2.13.0.dev20260610`). Dev versions are installed from the nightly source. | all |
| `DEVTOOLSET_VERSION` | `13` | GCC toolset version | builder |
| `CANN_VERSION` | `9.1.0` | CANN version number | dev |
| `CANN_PRODUCT` | `910b` | CANN operator package product type | dev |
| `INSTALL_NNAL` | `0` | Whether to install the NNAL neural network acceleration library | dev |
| `CANN_RELEASE_TRAIN` | - | CANN release version number. Specify it manually only when `CANN_VERSION` differs from the default value. | dev |

#### Usage Examples

##### Scenario 1: Build the builder image

```Shell
docker build -t op-plugin-builder:v1 \
    --target builder \
    --build-arg PY_VERSION=3.10 \
    .
```

##### Scenario 2: Build the dev image

```Shell
docker build -t op-plugin-builder:v1 \
    --target dev \
    --build-arg TORCH_VERSION=2.13.0 \
    --build-arg PY_VERSION=3.10 \
    --build-arg CANN_VERSION=9.1.0 \
    --build-arg CANN_PRODUCT=910b \
    .
```

> The dev stage is based on builder. It inherits all compilation tools and Python dependencies, and then adds CANN.
> When specifying a CANN version, you must also provide `CANN_RELEASE_TRAIN`. For details, see [Build Argument Reference](#build-argument-reference).
> **About CANN versions and release trains**: The CANN `.run` packages on OBS are stored in directories by release train (such as `CANN%209.1.T1` and `CANN%209.1.0`). The directory name cannot be automatically derived from the version number. Therefore, when `CANN_VERSION` differs from the default value `9.1.0`, you must specify the corresponding release version through `CANN_RELEASE_TRAIN` at the same time. Otherwise, the build fails and exits. Go to the [Ascend official download page](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910beta1/softwareinst/instg/instg_0008.html?OS=openEuler&InstallType=local) to find the directory name corresponding to the target version.

#### CANN Product Mapping

| Product Code | Corresponding Product |
|----------|----------|
| `910b` | Atlas A2 products |
| `910` | Atlas training products |
| `310p` | Atlas inference products |
| `310b` | Atlas 200I/500 A2 inference |
| `A3` | Atlas A3 products |
| `950` | Atlas 350 accelerator card |

### 2.2 Building with the Script

> `builder.sh` is a **Linux build script** that automatically builds the image and starts the container.

#### Parameter Description

| Parameter | Description |
|------|------|
| `-p, --python VERSION` | Python version: 3.10, 3.11, 3.12, 3.13 (default: 3.10) |
| `--torch-version VER` | PyTorch version, in `x.x.x` format (such as `2.13.0`) or a dev version (such as `2.13.0.dev20260610`). Default: `2.13.0`. |
| `--no-cache` | Do not use the Docker cache when building the image |
| `--cann` | Build the dev image (including the CANN runtime environment). Builds the builder image by default. |
| `--cann-version VER` | CANN version (default: 9.1.0) |
| `--cann-product PROD` | CANN product type: 950, A3, 910b, 910, 310p, 310b (default: 910b) |
| `--cann-release-train VER` | CANN release version number, such as `CANN%209.1.0`. **Required** when `--cann-version` differs from the default value. |
| `--nnal` | Install the CANN NNAL neural network acceleration library (must be used together with `--cann`) |
| `-h, --help` | Display help information |

#### Usage Examples

```Shell
bash builder.sh                                          # Default: Python 3.10, excluding CANN
bash builder.sh -p 3.11                                  # Use Python 3.11
bash builder.sh --cann                                   # Include CANN (default 910b ops)
bash builder.sh --cann --cann-product A3                 # Include CANN for Atlas A3
bash builder.sh --cann --cann-version 9.0.0 \
    --cann-release-train CANN%209.0.0 \
                                                          # Specify a CANN version (the corresponding release train must also be provided)
bash builder.sh --cann --nnal                            # Include CANN + NNAL
bash builder.sh --cann --no-cache                        # Include CANN without using the cache
```

## 3 Starting the Container

> TorchNPU **compilation** does not require CANN/driver. CANN and the NPU driver are required only at **runtime** (`import torch_npu` and invoking NPU operators). Therefore, select different startup methods based on the image type.
>
> If the image has already been built through `builder.sh`, the script automatically builds the image and starts the container. You can run the following `docker exec` command to enter the container. The remaining commands in this section apply only to the scenario where you manually run `docker build` and then need to start the container yourself.

### Scenario 1: builder image

Only the source code needs to be mounted. No NPU driver passthrough is required. The following commands must be run in the `op-plugin/docker/devel` directory, which is consistent with the working directory of the manual build steps:

```Shell
docker rm -f op-plugin-builder 2>/dev/null

docker run -d --rm \
    --name op-plugin-builder \
    -v $(pwd)/../..:/home/op-plugin \
    -e PY_VERSION=3.10 \
    op-plugin-builder:v1 \
    tail -f /dev/null
```

### Scenario 2: dev image

The NPU driver, device nodes, and the npu-smi tool need to be passed through:

```Shell
docker rm -f op-plugin-builder 2>/dev/null

docker run -d --rm \
    --name op-plugin-builder \
    --privileged \
    -v /dev:/dev \
    -v $(pwd)/../..:/home/op-plugin \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons \
    -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi \
    -v /var/log/npu:/usr/slog \
    -e PY_VERSION=3.10 \
    -e LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/base:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver \
    op-plugin-builder:v1 \
    tail -f /dev/null
```

Parameter description:

| Parameter | Purpose |
|------|------|
| `--privileged -v /dev:/dev` | Passes through all NPU character devices (davinci*/davinci_manager/devmm_svm/hisi_hdc) to avoid specifying `--device` one by one |
| `-v /usr/local/Ascend/driver` | Host machine driver library and firmware, required by the CANN runtime |
| `-v /usr/local/Ascend/add-ons` | Driver add-ons (such as profiler) |
| `-v /usr/local/sbin/npu-smi` | NPU status viewing tool (depends on the .so files in driver/lib64) |
| `-v /var/log/npu` | NPU log output directory |
| `-e LD_LIBRARY_PATH=...` | Enables npu-smi and CANN to find dependencies such as `libc_sec.so`/`libdrvdsmi_host.so` |

Verify that the NPU is visible in the container:

```Shell
docker exec op-plugin-builder npu-smi info
```

If the NPU card list is displayed, the mounting is successful.

> `--privileged` is used only to simplify device passthrough. If you need minimum permissions, use explicit `--device=/dev/davinci0 --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc` instead (each card requires a separate `--device`).

Enter the container:

```Shell
docker exec -it op-plugin-builder bash
```

After entering the container, switch to the OpPlugin source code directory:

```Shell
cd /home/op-plugin
```

Build OpPlugin:

```Shell
bash ci/build.sh --python=3.10
```

After the build is complete, the generated wheel is located in the dist directory:

```Shell
ls -lh dist/
```

## Appendix: Windows Environment Reference

> This appendix is for Windows users only. On Windows, the bash that `builder.sh` depends on is usually unavailable (the WSL entry `bash.exe` points to the `docker-desktop` distribution by default, which is not a complete Linux), and MSYS path conversion causes `docker run -v` mounting to fail. It is recommended that you directly use equivalent PowerShell commands to run the process described above.

The main differences between the Windows command format and Linux are as follows:

- **Working directory**: Enter the `op-plugin\docker\devel` directory.
- **Path separator**: Use the backslash `\` instead of the forward slash `/`.
- **Line continuation**: PowerShell uses the backtick `` ` `` instead of the backslash `\`.
- **Mount path**: Use the Windows style (`E:\...`). Docker Desktop for Windows converts it automatically. Do not use the MSYS style (`/e/...`).
- **Error redirection**: Use `2>$null` instead of `2>/dev/null` to suppress error output when deleting an existing container.

Refer to the Linux process above and rewrite the relevant commands into equivalent PowerShell commands according to the preceding rules.
