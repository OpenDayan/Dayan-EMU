/* profile_loader.cpp — RVT_PERF_PROFILE ini 加载器（第一刀）
 * 规则（见 docs/profile-loader-criteria-20261130.md）：
 *  - env > profile > 默认：仅在目标 env 未设置时才 setenv
 *  - 未知 section / 未知键 -> 非零退出并打印
 *  - 值含「未测」-> 不设置，记 WARN
 *  - 日志打印 profile 文件 sha256
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <string>
#include <vector>
#include <map>

namespace {

struct KeyDef { const char *section; const char *key; const char *env; };

const KeyDef kKeys[] = {
  {"lsu","alt_factor","RVT_PERF_LSU_ALT_FACTOR"},
  {"lsu","chain_factor","RVT_PERF_LSU_CHAIN_FACTOR"},
  {"lsu","chain_chunks","RVT_PERF_LSU_CHAIN_CHUNKS"},
  {"lsu","cont_min_chunks","RVT_PERF_LSU_CONT_MIN_CHUNKS"},
  {"lsu","cont_d2u_bw_x100","RVT_PERF_LSU_CONT_D2U_BW_X100"},
  {"lsu","cont_u2d_bw_x100","RVT_PERF_LSU_CONT_U2D_BW_X100"},
  {"lsu","d2u_startup","RVT_PERF_LSU_D2U_STARTUP"},
  {"lsu","u2d_startup","RVT_PERF_LSU_U2D_STARTUP"},
  {"lsu","queued_no_startup","RVT_PERF_LSU_QUEUED_NO_STARTUP"},
  {"lsu","dma_model","RVT_PERF_LSU_DMA_MODEL"},
  {"lsu","dram_per_chunk","RVT_PERF_LSU_DRAM_PER_CHUNK"},
  {"lsu","cont_per_chunk","RVT_PERF_LSU_CONT_PER_CHUNK"},
  {"lsu","mat_dma_dedup","RVT_PERF_MAT_DMA_DEDUP"},
  {"scalar","tcsr_write_latency","RVT_PERF_TCSR_WRITE_LATENCY"},
  {"scalar","tcsr_read_latency","RVT_PERF_TCSR_READ_LATENCY"},
  {"scalar","scoreboard_latency","RVT_PERF_SCOREBOARD_LATENCY"},
  {"scalar","scalar_write_cycles","RVT_PERF_SCALAR_WRITE_CYCLES"},
  {"scalar","cflush_write_cycles","RVT_PERF_CFLUSH_WRITE_CYCLES"},
  {"vec","fork_pricing","RVT_PERF_VEC_FORK_PRICING"},
  {"global","fixed_startup","RVT_PERF_FIXED_STARTUP"},
  /* 2026-12-03（外部审计 P0-1）：1c-2t 交付必需、原先只在注释里的键 */
  {"mat","phase_x100","RVT_PERF_MAT_V2_PHASE_X100"},
};

/* 第二刀才接通的键：已知但本版不生效（遇非「未测」值 -> 报错，避免以为生效） */
/* 第二刀才接通的键 + 其编译期常量（用于判定「值是否与常量相同」） */
struct DefKey { const char *key; unsigned long long konst; };
const DefKey kDeferredConst[] = {
  {"price_other_x1000", 1000}, {"price_dep_sh_x1000", 7011},
  {"price_indep_sh_x1000", 7007}, {"price_fp32_x1000", 10995},
  {"price_triple_x1000", 26956}, {"price_unary_x1000", 23992},
  {"price_ext17_x1000", 7005}, {"price_u2v_x1000", 7008},
  {"price_from_gpr_x1000", 7011},
};

const char *kMetaSections[] = {"platform"};
const char *kMetaKeys[] = {"name","sim_version","config_name","testcluster_sha256",
  "npu_os_sha256","npu_os_api_sha256","cores","mat","vec_groups_per_core",
  "uram_banks_per_core","uram_bytes_per_core","mat_bf16_tflops"};

bool is_meta_key(const char *k) {
  for (const char *m : kMetaKeys) if (std::strcmp(k, m) == 0) return true;
  return false;
}
const DefKey *find_deferred(const char *k) {
  for (const auto &d : kDeferredConst) if (std::strcmp(d.key, k) == 0) return &d;
  return nullptr;
}
const KeyDef *find_key(const char *sec, const char *k) {
  for (const auto &d : kKeys)
    if (std::strcmp(d.section, sec) == 0 && std::strcmp(d.key, k) == 0) return &d;
  return nullptr;
}
std::string trim(std::string s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace((unsigned char)s[a])) ++a;
  while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
  return s.substr(a, b - a);
}

} /* namespace */

/* 返回 0 表示继续；非 0 表示应退出 */
int profile_load_early(void)
{
  const char *path = std::getenv("RVT_PERF_PROFILE");
  if (!path || !*path) return 0;

  FILE *f = std::fopen(path, "r");
  if (!f) { std::fprintf(stderr, "[PROFILE] ERROR cannot open %s\n", path); return 2; }

  /* sha256：借系统 sha256sum（Ubuntu 必有） */
  {
    char cmd[1024];
    std::snprintf(cmd, sizeof cmd, "sha256sum '%s' 2>/dev/null", path);
    FILE *p = popen(cmd, "r");
    if (p) {
      char buf[256] = {0};
      if (std::fgets(buf, sizeof buf, p)) std::fprintf(stderr, "[PROFILE] sha256=%s", buf);
      pclose(p);
    }
  }

  char line[512];
  std::string section;
  std::vector<std::string> unmeasured;
  int applied = 0;
  while (std::fgets(line, sizeof line, f)) {
    std::string s = trim(line);
    if (s.empty() || s[0] == '#' || s[0] == ';') continue;
    if (s.front() == '[' && s.back() == ']') {
      section = trim(s.substr(1, s.size() - 2));
      continue;
    }
    size_t eq = s.find('=');
    if (eq == std::string::npos) continue;
    std::string key = trim(s.substr(0, eq));
    std::string val = trim(s.substr(eq + 1));
    size_t hash = val.find('#');
    if (hash != std::string::npos) val = trim(val.substr(0, hash));

    if (std::strcmp(section.c_str(), "platform") == 0 && is_meta_key(key.c_str())) continue;
    if (const DefKey *dk = find_deferred(key.c_str())) {
      if (val.find("\xe6\x9c\xaa\xe6\xb5\x8b") != std::string::npos) { unmeasured.push_back(key); continue; }
      unsigned long long v = std::strtoull(val.c_str(), nullptr, 10);
      if (v != dk->konst) {
        std::fprintf(stderr, "[PROFILE] ERROR deferred key differs from compile-time constant (cut 2 not implemented): [%s] %s=%llu (const=%llu)\n",
                     section.c_str(), key.c_str(), v, dk->konst);
        std::fclose(f); return 3;
      }
      continue;   /* 与常量相同 ⇒ 无损，接受 */
    }
    const KeyDef *d = find_key(section.c_str(), key.c_str());
    if (!d) {
      std::fprintf(stderr, "[PROFILE] ERROR unknown key: [%s] %s (%s)\n",
                   section.c_str(), key.c_str(), path);
      std::fclose(f); return 4;
    }
    if (val.find("\xe6\x9c\xaa\xe6\xb5\x8b") != std::string::npos) { unmeasured.push_back(key); continue; }
    if (std::getenv(d->env)) { applied++; continue; } /* env 优先 */
    setenv(d->env, val.c_str(), 1);
    ++applied;
  }
  std::fclose(f);

  if (!unmeasured.empty()) {
    std::string list;
    for (size_t i = 0; i < unmeasured.size(); ++i) { if (i) list += ","; list += unmeasured[i]; }
    std::fprintf(stderr, "[PROFILE] WARN unmeasured keys: %s\n", list.c_str());
  }
  std::fprintf(stderr, "[PROFILE] applied %d key(s) from %s\n", applied, path);
  return 0;
}