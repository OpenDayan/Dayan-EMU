# Dayan-emu

## 编译

在 Linux 上使用与项目 CI 兼容的工具链。发布包构建需要 C++20、QEMU 构建依赖和 Dayan-base 的 RISC-V 固件工具链。

```sh
make deps
make sim             # 纯功能版，build/release/package/
make PERF_SIM=1 sim  # 性能版，build/release-perf/package/
```

可用 `JOBS=8` 调整构建并发数。本地发布产物在 `build/dist/`。GitLab 标签流水线发布功能包、带 `-perf-` 标记的性能包及各自的 SHA-256 校验文件。性能配置 JSON 随性能包附带，也可以从 Release 单独下载。解压后可直接在包内运行 `./dayan-sim`。

## 配置文件

性能版通过 `RVT_PERF_PROFILE` 加载一个 JSON 文件。不设置时使用内置默认值。根对象需声明 `"schema_version": 1`，`scheduler`、`mat` 和 `legacy` 可省略。加载器会拒绝重复字段、未知字段和越界值。下面的最小示例将向量 CPI 设为 1。

```json
{
  "schema_version": 1,
  "scheduler": {
    "vec_cpi_x1000": 1000
  }
}
```

完整示例 `small-1c2t.json` 和校验格式 `profile.schema.json` 位于源码的 `perf/profiles/` 下，性能包中的对应目录为 `perf-profiles/`。

### `scheduler`

字段接受无符号 32 位整数。时钟和共享带宽字段须为正数，延迟字段允许为 0。

| 字段 | 单位或用途 | 内置值 |
| --- | --- | --- |
| `cpi_x1000` | QEMU 指令 CPI × 1000 | 1000 |
| `uram_bw_n` | 集群 URAM 带宽，单位为 32 B/cycle | 16 |
| `dram_read_bw_x100`、`dram_write_bw_x100` | 集群外存读写带宽，单位为 0.01 B/cycle | 4250、6400 |
| `dram_linear_read_bw_x100` | 单条连续外存读的带宽上限，单位同上。0 表示沿用共享上限 | 0 |
| `dram_read_latency`、`dram_write_latency` | 外存读写启动周期 | 367、207 |
| `dram_strided_read_latency` | 非转置、非 gather/scatter 跨步外存读的启动周期 | 省略时取 `dram_read_latency` |
| `dram_read_tail_latency`、`dram_write_tail_latency` | 外存读写尾延迟周期 | 0、0 |
| `lsu_uram_startup_latency`、`lsu_uram_tail_latency` | U2U DMA 启动和尾延迟周期 | 0、0 |
| `mat_startup_latency`、`mat_tail_latency` | MAT 计算指令启动和尾延迟周期 | 启动沿用旧模型的固定项，尾延迟为 0 |
| `vec_startup_latency`、`vec_tail_latency` | 整个 `vfork` 的启动和尾延迟周期 | 0、0 |
| `vec_cpi_x1000` | 动态 VEC 指令 CPI × 1000。1000 表示 1 CPI，0 使用原估价 | 0，1c-2t 示例为 1000 |

`RVT_PERF_CPI_X1000` 和 `RVT_PERF_URAM_BW_N` 分别覆盖 JSON 中的同名时钟和 URAM 带宽设置。表中的内置值用于相应字段缺省时，完整 1c-2t 示例包含独立的 DMA 标定值。

### `mat`

提供 `mat` 时，下表字段全部必填。尺寸为 1–65535 的整数，参考区域须按原生输出 tile 整除。版本号写在根对象。

| 字段 | 含义 | 1c-2t 示例 |
| --- | --- | --- |
| `tile_m`、`tile_n` | 原生输出 tile 的行、列数 | 4、8 |
| `tile_k_16bit`、`tile_k_8bit`、`tile_k_4bit` | 对应计算类别每个归约 tile 的逻辑 K 元素数 | 16、32、128 |
| `cohort_tiles_m`、`cohort_tiles_n` | 每个 cohort 沿 M、N 的原生 tile 数 | 2、2 |
| `phase_reference_m`、`phase_reference_n` | 相位代价的参考区域行、列数 | 32、16 |

省略 `mat` 时使用内置 16×8 几何，`RVT_PERF_MAT_TILE_M`、`RVT_PERF_MAT_TILE_N` 可覆盖其 M、N 尺寸。提供 `mat` 时以该对象为准。

### `legacy`

使用原有的 `RVT_PERF_*` 键。值为 JSON 整数，schema 标注的开关也接受布尔值。同名环境变量优先于 JSON。随包示例中的 `RVT_PERF_MAT_V2_PHASE_X100` 是参考区域的相位代价 × 100，`RVT_PERF_LSU_ALT_FACTOR` 和 `RVT_PERF_LSU_CHAIN_FACTOR` 是旧 U2U 估价的百分比系数，`RVT_PERF_TCSR_READ_LATENCY` 和 `RVT_PERF_TCSR_WRITE_LATENCY` 是普通 TCSR 预算周期。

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
