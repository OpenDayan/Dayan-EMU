# Dayan-emu

## 编译

在 Linux 上使用与项目 CI 兼容的工具链。发布包构建需要 C++20、QEMU 构建依赖和 Dayan-base 的 RISC-V 固件工具链。

打包还需要支持 RISC-V 的 GDB。Ubuntu/Debian 可运行 `sudo apt-get install gdb-multiarch` 安装；也可通过 `DAYAN_SIM_GDB=/path/to/gdb` 指定已有工具。

```sh
make deps
make sim             # 纯功能版，build/release/package/
make PERF_SIM=1 sim  # 性能版，build/release-perf/package/
```

可用 `JOBS=8` 调整构建并发数。本地发布产物在 `build/dist/`。GitLab 标签流水线发布功能包、带 `-perf-` 标记的性能包及各自的 SHA-256 校验文件。性能配置 JSON 随性能包附带，也可以从 Release 单独下载。解压后可直接在包内运行 `./dayan-sim`。

### URAM 容量与 FlexVec

`make sim` 和 `make device-tests` 默认使用 QEMU 定义的每核 URAM 容量，当前为 768 KiB。设置 `DAYAN_SIM_URAM_KIB` 可选择 768、1536 或 2048 KiB。Full 自 v0.9.0 起使用 2048 KiB。构建脚本仅在独立的构建工作树中调整 QEMU 容量，CModel、HAL 和固件同步使用该值。核间地址步长始终为 2 MiB。容量选项只改变存储容量，计算吞吐仍由性能配置决定。

```sh
DAYAN_SIM_URAM_KIB=2048 make sim
./build/release-uram2048k/package/dayan-sim --version
DAYAN_SIM_URAM_KIB=2048 make device-tests DEVICE_TESTS=VEC/vec_uram_layout_test
```

FlexVec 的 TCSR 65–68 用低 20 位保存字节步长，高两位依次选择 32、64、128、256 B 行宽。TCSR 69–72 和 73–76 分别为四个 s、四个 v 迭代器的 24 位 `SwizzleMBS`，复位为零。原有 20 位步长写法仍按 32 B 行宽访问。向量读写和带选择器的掩码写在加上基址、迭代值和行列偏移后逐个 32 B 块重排。无选择器的掩码读保持连续访问。

## 配置文件

性能版通过 `RVT_PERF_PROFILE` 加载一个 JSON 文件。不设置时使用内置默认值。根对象需声明 `"schema_version": 2`，`scheduler`、`mat` 和 `macro` 可省略。所有性能参数在 JSON 中设置。加载器会拒绝旧版本、重复字段、未知字段和越界值。

```json
{
  "schema_version": 2,
  "scheduler": {
    "vec_cpi_x1000": 1000
  }
}
```

完整示例 `small-1c2t.json` 和校验格式 `profile.schema.json` 位于源码的 `perf/profiles/` 下，性能包中的对应目录为 `perf-profiles/`。

### `scheduler`

字段接受无符号 32 位整数。CPI 和共享带宽须为正数，延迟字段允许为 0。

| 字段 | 单位或用途 | 内置值 |
| --- | --- | --- |
| `cpi_x1000` | QEMU 指令 CPI × 1000 | 1000 |
| `clock_lead_cycles` | QEMU 可领先待功能完成的最早预算的周期上限。0 关闭限制 | 30 |
| `uram_bw_n` | 集群 URAM 带宽，单位为 32 B/cycle | 16 |
| `dram_read_bw_x100`、`dram_write_bw_x100` | 集群外存读写带宽，单位为 0.01 B/cycle | 4250、6400 |
| `dram_linear_read_bw_x100` | 单条连续外存读的带宽上限，单位同上。0 表示沿用共享上限 | 0 |
| `dram_read_latency`、`dram_write_latency` | 外存读写启动周期 | 367、207 |
| `dram_strided_read_latency` | 非转置、非 gather/scatter 跨步外存读的启动周期 | 省略时取 `dram_read_latency` |
| `dram_read_tail_latency`、`dram_write_tail_latency` | 外存读写尾延迟周期 | 0、0 |
| `lsu_uram_startup_latency`、`lsu_uram_tail_latency` | U2U DMA 启动和尾延迟周期 | 0、0 |
| `mat_startup_latency`、`mat_tail_latency` | MAT 计算指令启动和尾延迟周期 | 0、0 |
| `vec_startup_latency`、`vec_tail_latency` | 整个 `vfork` 的启动和尾延迟周期 | 0、0 |
| `vec_cpi_x1000` | VEC 指令 CPI × 1000 | 1000 |

### `mat`

提供 `mat` 时，尺寸字段必填，接受 1–65535。参考区域须按原生输出 tile 整除。

| 字段 | 含义 | 1c-2t 示例 |
| --- | --- | --- |
| `tile_m`、`tile_n` | 原生输出 tile 的行、列数 | 4、8 |
| `tile_k_16bit`、`tile_k_8bit`、`tile_k_4bit` | 对应计算类别每个归约 tile 的逻辑 K 元素数 | 16、32、128 |
| `cohort_tiles_m`、`cohort_tiles_n` | 每个 cohort 沿 M、N 的原生 tile 数 | 2、2 |
| `phase_reference_m`、`phase_reference_n` | 相位代价的参考区域行、列数 | 32、16 |
| `phase_cycles_x100`（可选） | 参考区域每个 K 步的周期 × 100。实际取值至少为区域内输出 tile 数 × 100 | 1600 |
| `cohort_cycles`（可选） | 每个 cohort 每个 K 步的额外周期 | 0 |

省略 `mat` 时使用内置 16×8 tile。两个可选字段默认分别为 400 和 0。

### `macro`

各字段可省略，吞吐须为正数。

| 字段 | 单位或用途 | 内置值 |
| --- | --- | --- |
| `issue_cycles` | 每条指令的固定发射和握手周期 | 85 |
| `elements_per_cycle` | 逐元素和转换吞吐，单位为元素/周期 | 4 |
| `sfu_elements_per_cycle`、`reduce_elements_per_cycle` | SFU 和归约吞吐，单位为元素/周期 | 1、1 |

## 使用

启动后等待日志显示 `Dayan ready`，再在另一个终端运行 Host 算子。默认单核，可用 `-c` 选择核数。需要交互时省略 `--run`，或传 `--cli` 使用纯文本界面。

```sh
./build/release/package/dayan-sim --run -c 1 --socket /tmp/dayan-emu.sock
DAYAN_SERVER_SOCKET=/tmp/dayan-emu.sock /path/to/host_operator
```

使用 1c-2t 配置运行性能版。算子仍通过同一 Runtime socket 连接。

```sh
RVT_PERF_PROFILE=perf/profiles/small-1c2t.json \
  ./build/release-perf/package/dayan-sim --run -c 1 --socket /tmp/dayan-perf.sock
DAYAN_SERVER_SOCKET=/tmp/dayan-perf.sock /path/to/host_operator
```

运行裸机 ELF 或检查其他启动选项。

```sh
./build/release/package/dayan-sim --run --elf /path/to/device-test.elf
./build/release/package/dayan-sim --help
```

性能模型与接入说明见 [README-perf-arch.md](README-perf-arch.md)。
