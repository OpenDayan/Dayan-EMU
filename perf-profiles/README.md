# perf-profiles

性能模型（`README-perf.md`）的**平台配置档案**。一份 profile = 一个平台的一整套实测常数。

## 用法

```bash
RVT_PERF_PROFILE=perf-profiles/small-1c2t-v077.ini ./scripts/run.sh --binary demos/matmul_bf16_1c 512 384 256
```

优先级：**env > profile > 代码默认**（env 已设的键不会被 profile 覆盖）。

## 校验

每次加载会打印：

```
[PROFILE] sha256=<sha256>  <path>
[PROFILE] applied <n> key(s) from <path>
```

请与下表登记的 sha256 比对（不一致说明文件被改过）：

| profile | 平台 | sha256 | 说明 |
|---|---|---|---|
| `small-1c2t-v077.ini` | 1c-2t（single tiny cluster）| `20e54adaea90f4f126fd36a44217423f816ec646e2402d81931d1a5f3ea72783` | L1–L5 按实测回填；L6 标 D 接口阻塞 |

> L3 相位（`RVT_PERF_MAT_V2_PHASE_X100=1600`）不在 profile 键表内，需用 env 传；见 `README-perf.md` §2。

## 约定

- 新增 profile：照抄一份只改要动的键，**不要**删除「未测」行以外的结构；
- 未知键会让加载器**报错退出**（防止拼错后静默不生效）；
- 值写「未测」= 该键不设置，加载时告警；
- profile 只放**实测值 + 出处注释**，不放推导或拟合值。
