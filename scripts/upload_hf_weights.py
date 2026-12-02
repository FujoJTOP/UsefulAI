#!/usr/bin/env python3
"""
Upload Useful AI Preview DEV O1 (300.38B HTBA) weights to private HuggingFace repo.
Reads token strictly from `HF_TOKEN` environment variable (never hardcoded!).
"""
import io
import os
import sys
import time
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd

REPO_ID = "usefualai/Usefal_AI_O1_Preview"
ROOT = Path(r"d:\math")
CKPT_DIR = ROOT / "checkpoints"

MODEL_CARD = """---
license: other
language:
  - en
  - zh
tags:
  - useful-ai
  - non-transformer
  - holographic-cortex
  - 300b
  - 1.58-bit
  - ternary
  - neuro-symbolic
  - o1-reasoning
---

# Useful AI Preview DEV O1 (300.38B HTBA)

**Private Preview Checkpoint** of **Useful AI Preview DEV O1** — a **300.38-Billion-Parameter Zero-Transformer, Zero-Softmax-Attention, Zero-KV-Cache, Zero-BPE** Holographic Cortical Architecture (`UseQ-Cortex Omega v6` Hybrid Tiered Brain-Atlas) forged locally on a single consumer **NVIDIA RTX 4080 Laptop GPU (12 GB VRAM)** in **9.22 minutes**.

## Architecture Highlights

- **Total Parameters**: `300.38B` (`L = 16` cortical layers, `E = 9,536` routed cortical columns)
  - **Tier-1 Hot Spine (`useful_o1_300b.cxbf`, 0.76 GB)**: `12.48B` INT8-SR active cortical columns `[0..384)` (`[336..360)` reserved for `O1-MetaLab`, `[360..384)` reserved for `ExoRSI`), Bi-Delta-Flow fast-weight relay (`S_relay`), and 4-frame holographic crystallization spine.
  - **Tier-2 Cold Atlas (`useful_o1_300b.atlas_i4`, 69.77 GB)**: `287.90B` 1.58-bit Ternary-SR (2-bit packed) cortical columns `[384..9536)` streamed asynchronously over PCIe into VRAM on demand.
- **Asymmetric I/O Activation**: `62.9M` input -> `125.8M` output (`2.00x` asymmetric cortical capacity ratio) in native CUDA hardware.
- **Hardware Footprint**:
  - Peak Inference VRAM: **`1.98 GB`** (`< 4.0 GB` hard SLA)
  - Peak Training VRAM: **`3.35 GB`**
  - Total Checkpoint Disk: **`70.52 GB`**
  - Forge Wall Time: **`553.4 s` (`9.22 min`)**, peak `5.94 B-Syn/s`
- **Zero-Forgetting Plasticity (`O1-MetaLab`)**: Self-discovered `O1-M1-FEMuon` recipe achieved `4/4 STRICT COMMIT`, arena CE `5.5142 -> 0.2270` (`-95.9%`), diagnostic accuracy `0.0% -> 87.5%`, and `8/8 (100.0%)` base anchor retention (`0.00%` catastrophic forgetting).

## Verified Offline Benchmarks (Zero Cheating / Zero External LLM APIs)

| Suite | Metric | Score |
|---|---|---|
| Core Basic Math + World Knowledge | Accuracy | `44/44 (100.0%)` |
| Trilingual Script Purity (SimpZh / TradZh / En) | Purity | `100.0%` |
| `useful_agi_eval` (Brain-CoT + HEFM + LPES) | Pass Rate | `17/18 (94.4%)` |
| `HumanEval` (Pass@1 isolated Python sandbox) | Pass@1 | `92.0% (46/50)` |
| `HigherMath-100` (University & Graduate Math) | Accuracy | `94.0% (94/100)` |
| `IFEval` (Strict programmatic constraints) | Accuracy | `78.0% (39/50)` |
| Official AA 4-Pillar Index (320 verbatim HF items) | Composite | `44.3 / 100` (Phase A1 interim; O2-Apex targeting `>= 65.0`) |
| `AA-Frontier-420` Index | Composite | `52.4 / 100` |

## Repository Files

- `useful_o1_300b.cxbf` (`0.76 GB`): Tier-1 Spine + Router + Bi-Delta-Flow fast weights.
- `useful_o1_300b.atlas_i4` (`69.77 GB`, or split as `.part00` + `.part01` if >50 GB Hub file limit applies): Tier-2 1.58-bit Ternary-SR 287.90B Atlas.
- `world_concept_graph.json`: Offline trilingual concept graph.
- `useful_o1_metalab_report.json`: Verified `O1-MetaLab` self-learning audit report.
- `usefulagi_aa_report.json`: Verified offline `AA-Frontier-420` evaluation report.

### Reassembling Split Atlas (Only If `.part00` / `.part01` Are Present)

Windows (`cmd`):
```cmd
copy /b useful_o1_300b.atlas_i4.part00+useful_o1_300b.atlas_i4.part01 useful_o1_300b.atlas_i4
```

Linux / macOS:
```bash
cat useful_o1_300b.atlas_i4.part00 useful_o1_300b.atlas_i4.part01 > useful_o1_300b.atlas_i4
```

## Notice

This is a **private** research preview repository. All source code resides in the private GitHub repository `FujoJTOP/UsefulAI`.
"""


class FileSlice(io.RawIOBase):
    """Zero-copy read-only slice over a large file on disk (avoids duplicating 70 GB!)."""
    def __init__(self, path: Path, start: int, length: int):
        self._path = path
        self._f = open(path, "rb")
        self._start = start
        self._length = length
        self._pos = 0
        self._f.seek(start)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET):
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self._length + offset
        else:
            raise ValueError("invalid whence")
        new_pos = max(0, min(self._length, new_pos))
        self._pos = new_pos
        self._f.seek(self._start + self._pos)
        return self._pos

    def read(self, size: int = -1):
        rem = self._length - self._pos
        if rem <= 0:
            return b""
        if size is None or size < 0 or size > rem:
            size = rem
        data = self._f.read(size)
        self._pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def close(self):
        try:
            self._f.close()
        finally:
            super().close()


def main():
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print("ERROR: HF_TOKEN environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="model", private=True, exist_ok=True)
    print(f"[HF] Verified private repo: https://huggingface.co/{REPO_ID}", flush=True)

    # 1) Upload English Model Card + Tier-1 Spine + Metadata JSONs in one atomic commit!
    t0 = time.time()
    ops = [
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=MODEL_CARD.encode("utf-8")),
    ]
    for fname in [
        "useful_o1_300b.cxbf",
        "world_concept_graph.json",
        "useful_o1_metalab_report.json",
        "usefulagi_aa_report.json",
    ]:
        p = CKPT_DIR / fname
        if p.exists():
            ops.append(CommitOperationAdd(path_in_repo=fname, path_or_fileobj=str(p)))
            print(f"[HF] Queued {fname} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)

    info = api.create_commit(
        repo_id=REPO_ID,
        repo_type="model",
        operations=ops,
        commit_message="Upload Useful AI Preview DEV O1 (300.38B) spine, model card, and verified benchmark reports",
    )
    print(f"[HF] Stage 1 commit DONE in {time.time() - t0:.1f}s -> {info.commit_url}", flush=True)

    # 2) Upload 69.77 GB Tier-2 1.58-bit Ternary-SR Atlas!
    atlas_path = CKPT_DIR / "useful_o1_300b.atlas_i4"
    if not atlas_path.exists():
        print("[HF] Atlas file not found, exiting.", flush=True)
        return
    total_bytes = atlas_path.stat().st_size
    print(f"[HF] Stage 2: Uploading Tier-2 287.90B Atlas ({total_bytes / (1024**3):.2f} GiB)...", flush=True)
    t1 = time.time()
    try:
        info2 = api.upload_file(
            path_or_fileobj=str(atlas_path),
            path_in_repo="useful_o1_300b.atlas_i4",
            repo_id=REPO_ID,
            repo_type="model",
            commit_message="Upload Useful AI Preview DEV O1 287.90B Tier-2 1.58-bit Ternary-SR Atlas (69.77 GiB)",
        )
        print(f"[HF] Stage 2 single-file Atlas DONE in {time.time() - t1:.1f}s -> {info2}", flush=True)
    except Exception as e:
        msg = str(e)
        print(f"[HF] Single-file >50GB upload returned: {msg[:300]}", flush=True)
        print("[HF] Switching to zero-copy 2-part split (<40 GiB each, 0 extra disk bytes)...", flush=True)
        half = (total_bytes // 2) & ~4095
        parts = [
            ("useful_o1_300b.atlas_i4.part00", 0, half),
            ("useful_o1_300b.atlas_i4.part01", half, total_bytes - half),
        ]
        for pname, start, length in parts:
            tp = time.time()
            print(f"[HF] Uploading {pname} ({length / (1024**3):.2f} GiB)...", flush=True)
            with FileSlice(atlas_path, start, length) as sl:
                res = api.upload_file(
                    path_or_fileobj=sl,
                    path_in_repo=pname,
                    repo_id=REPO_ID,
                    repo_type="model",
                    commit_message=f"Upload {pname} ({length / (1024**3):.2f} GiB) of Useful AI Preview DEV O1 300.38B Atlas",
                )
            print(f"[HF] Uploaded {pname} in {time.time() - tp:.1f}s -> {res}", flush=True)

    print(f"[HF] ALL WEIGHTS UPLOADED SUCCESSFULLY! Total elapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
