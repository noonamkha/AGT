
import torch
from collections import defaultdict
import math
from typing import Dict, Any, Optional
DTYPE_BYTES = {
    torch.float32: 4, torch.float: 4,
    torch.float16: 2, torch.half: 2,
    torch.bfloat16: 2,
    torch.float64: 8, torch.double: 8,
    torch.int8: 1, torch.uint8: 1, torch.bool: 1,
    torch.int16: 2, torch.short: 2,
    torch.int32: 4, torch.int: 4,
    torch.int64: 8, torch.long: 8,
}

@torch.no_grad()
def _flat_grad(p: torch.nn.Parameter):
    g = p.grad
    if g is None:
        return None
    if g.is_sparse or g.layout == torch.sparse_coo:
        g = g.coalesce().values()
    return g.detach().to(torch.float32).reshape(-1)

def _prefix_key(name: str, depth: int) -> str:
    """
    把参数名按 '.' 切分，仅取前 depth 段作为分组键。
    例如 name='encoder.layer.0.attn.q_proj.weight':
      depth=1 -> 'encoder'
      depth=2 -> 'encoder.layer'
      depth=3 -> 'encoder.layer.0'
    """
    parts = name.split('.')
    if depth <= 0:
        return name  # 不裁剪
    depth = min(depth, len(parts))
    return '.'.join(parts[:depth])

@torch.no_grad()
def grad_min_max_mean_coarse(
    model: torch.nn.Module,
    *,
    prefix_depth: int = 1,   # 分组粒度：取前 N 段。1=很粗，2=中等
):
    """
    返回：
      - overall: 全局 {min, max, mean, count}
      - groups : dict[group_key] -> {min, max, mean, count}
    使用方法：prefix_depth=1/2/3 调整粗细。
    """
    groups = defaultdict(lambda: {"sum": 0.0, "count": 0, "min": float('inf'), "max": float('-inf')})
    overall = {"sum": 0.0, "count": 0, "min": float('inf'), "max": float('-inf')}
    # total_norms = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        g = _flat_grad(p)
        if g is None or g.numel() == 0:
            continue

        k = _prefix_key(name, prefix_depth)
        g_min = torch.amin(g).item()
        g_max = torch.amax(g).item()
        g_sum = g.sum().item()
        n = g.numel()

        grp = groups[k]
        grp["sum"] += g_sum
        grp["count"] += n
        grp["min"] = min(grp["min"], g_min)
        grp["max"] = max(grp["max"], g_max)

        overall["sum"] += g_sum
        overall["count"] += n
        overall["min"] = min(overall["min"], g_min)
        overall["max"] = max(overall["max"], g_max)
    
    total_norm = torch.norm(torch.stack([
            p.grad.cpu().detach().float().norm() for p in model.parameters() if p.grad is not None
        ]), 2).item()
    def finalize(d):
        if d["count"] == 0:
            return {"min": None, "max": None, "mean": None, "count": 0}
        return {"min": d["min"], "max": d["max"], "mean": d["sum"]/d["count"], "count": d["count"]}

    result_groups = {k: finalize(v) for k, v in groups.items()}
    result_overall = finalize(overall)
    return {"total_norm":total_norm,"overall": result_overall, "groups": result_groups}

def pretty_print_grad_min_max_mean(stats, topk: int = 20):
    ov = stats["overall"]
    print(f"[Overall] count={ov['count']:,}  min={ov['min']:.6g}  max={ov['max']:.6g}  mean={ov['mean']:.6g}")
    # 选取梯度范围（max-mean 或 mean-min）大的前 topk 组，便于快速定位异常层
    items = list(stats["groups"].items())
    items.sort(key=lambda kv: abs(kv[1]["max"] - kv[1]["mean"]) + abs(kv[1]["mean"] - kv[1]["min"]), reverse=True)
    for k, v in items[:topk]:
        print(f"  {k:<48} min={v['min']:.6g}  max={v['max']:.6g}  mean={v['mean']:.6g} (n={v['count']})")

def bytes_to_readable(n_bytes: int):
    gb = n_bytes / (1024**3)
    mb = n_bytes / (1024**2)
    if gb >= 1:
        return f"{gb:.3f} GB"
    return f"{mb:.3f} MB"

@torch.no_grad()
def trainable_params_report(model: torch.nn.Module, *, topk: int = 0):
    """
    返回一个包含以下键的 dict：
    - total_params: 可训练参数总数（element 个数）
    - total_bytes:  可训练参数总字节
    - by_dtype:     按 dtype 汇总的 {dtype_str: {"params": 个数, "bytes": 字节}}
    - details (可选): 若 topk>0，给出最大的 topk 个参数张量条目（name, shape, numel, dtype, bytes）
    """
    by_dtype = defaultdict(lambda: {"params": 0, "bytes": 0})
    details = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        numel = p.numel()
        dtype = p.dtype
        bpp = DTYPE_BYTES.get(dtype)
        if bpp is None:
            # 兜底：按元素 size() 估计
            bpp = p.element_size()
        nbytes = numel * bpp

        key = str(dtype).replace("torch.", "")
        by_dtype[key]["params"] += numel
        by_dtype[key]["bytes"]  += nbytes

        if topk > 0:
            details.append((name, tuple(p.shape), numel, key, nbytes))

    total_params = sum(v["params"] for v in by_dtype.values())
    total_bytes  = sum(v["bytes"]  for v in by_dtype.values())

    # 生成汇总
    report = {
        "total_params": total_params,
        "total_bytes": total_bytes,
        "by_dtype": {k: {"params": v["params"], "bytes": v["bytes"],
            "readable": bytes_to_readable(v["bytes"])}
            for k, v in by_dtype.items()},
        "readable_total": bytes_to_readable(total_bytes),
    }

    if topk > 0 and details:
        details.sort(key=lambda x: x[4], reverse=True)
        report["details"] = [
            {"name": n, "shape": s, "params": m, "dtype": d, "bytes": b,
            "readable": bytes_to_readable(b)}
            for (n, s, m, d, b) in details[:topk]
        ]
    return report


@torch.no_grad()
def _flat_tensor(x: torch.Tensor) -> torch.Tensor:
    """转 float32 的 1D 张量；稀疏取 values()。"""
    if x.is_sparse or x.layout == torch.sparse_coo:
        x = x.coalesce().values()
    return x.detach().to(torch.float32).reshape(-1)

def _prefix_key(name: str, depth: int) -> str:
    parts = name.split('.')
    depth = max(1, min(depth, len(parts)))
    return '.'.join(parts[:depth])

@torch.no_grad()
def check_model_stats(
    model: torch.nn.Module,
    *,
    which: str = "grad",            # "grad" 或 "param"
    prefix_depth: int = 1,          # 分组粒度（前 N 段）
    abnormal_abs_gt: Optional[float] = None,  # 若设置，则 |x|>阈值 视为异常
) -> Dict[str, Any]:
    """
    返回:
    {
      "overall": {"min","max","mean","count","has_nan","has_inf","abnormal_count"},
      "groups": {
         group_key: {"min","max","mean","count","has_nan","has_inf","abnormal_count"}
      }
    }
    说明:
      - which="grad": 检查 p.grad；"param": 检查 p.data
      - 稀疏梯度/参数自动取 values()
    """
    def init_bucket():
        return {
            "sum": 0.0, "count": 0,
            "min": float('inf'), "max": float('-inf'),
            "has_nan": False, "has_inf": False,
            "abnormal_count": 0
        }

    groups = defaultdict(init_bucket)
    overall = init_bucket()

    for name, p in model.named_parameters():
        if which == "grad":
            if (not p.requires_grad) or (p.grad is None):
                continue
            t = p.grad
        else:
            t = p.data

        if t is None:
            continue

        v = _flat_tensor(t)
        if v.numel() == 0:
            continue

        # NaN/Inf 统计（逐块）
        is_nan = torch.isnan(v)
        is_inf = torch.isinf(v)
        nan_cnt = int(is_nan.sum().item())
        inf_cnt = int(is_inf.sum().item())

        # 为了数值稳定，剔除 NaN 后计算 min/max/mean（Inf 参与 min/max 即得 ±Inf）
        safe = torch.where(is_nan, torch.zeros_like(v), v)

        gmin = torch.amin(safe) if safe.numel() > 0 else torch.tensor(float('nan'), dtype=torch.float32)
        gmax = torch.amax(safe) if safe.numel() > 0 else torch.tensor(float('nan'), dtype=torch.float32)
        gsum = safe.sum().item()
        n    = safe.numel()

        # 异常阈值计数（可选）
        if abnormal_abs_gt is not None:
            abn = torch.gt(torch.abs(safe), abnormal_abs_gt).sum().item()
        else:
            abn = 0

        key = _prefix_key(name, prefix_depth)
        # 更新分组
        B = groups[key]
        B["sum"]   += gsum
        B["count"] += n
        B["min"]    = min(B["min"], float(gmin))
        B["max"]    = max(B["max"], float(gmax))
        B["has_nan"] = B["has_nan"] or (nan_cnt > 0)
        B["has_inf"] = B["has_inf"] or (inf_cnt > 0)
        B["abnormal_count"] += int(abn)

        # 更新总体
        O = overall
        O["sum"]   += gsum
        O["count"] += n
        O["min"]    = min(O["min"], float(gmin))
        O["max"]    = max(O["max"], float(gmax))
        O["has_nan"] = O["has_nan"] or (nan_cnt > 0)
        O["has_inf"] = O["has_inf"] or (inf_cnt > 0)
        O["abnormal_count"] += int(abn)

    def finalize(bucket):
        if bucket["count"] == 0:
            return {"min": None, "max": None, "mean": None, "count": 0,
                    "has_nan": False, "has_inf": False, "abnormal_count": 0}
        return {
            "min": bucket["min"],
            "max": bucket["max"],
            "mean": bucket["sum"] / bucket["count"],
            "count": bucket["count"],
            "has_nan": bucket["has_nan"],
            "has_inf": bucket["has_inf"],
            "abnormal_count": int(bucket["abnormal_count"]),
        }

    result_groups = {k: finalize(v) for k, v in groups.items()}
    result_overall = finalize(overall)
    return {"overall": result_overall, "groups": result_groups}

def pretty_print_trainable(model, topk: int = 0):
    rep = trainable_params_report(model, topk=topk)
    print(f"[Trainable Params] total: {rep['total_params']:,}")
    print(f"[Trainable Size ] total: {rep['readable_total']} ({rep['total_bytes']:,} bytes)")
    print("By dtype:")
    for k, v in rep["by_dtype"].items():
        print(f"  - {k:<9} : {v['params']:,} params, {v['readable']} ({v['bytes']:,} bytes)")
    if topk > 0 and "details" in rep:
        print(f"\nTop-{topk} largest trainable tensors:")
        for item in rep["details"]:
            print(f"  * {item['name']:<50} {item['shape']!s:<20} "
                f"{item['params']:,} params, {item['dtype']:<8} {item['readable']}")

    return rep


@torch.no_grad()
def model_stats(model, include_buffers: bool = False, per_tensor: bool = False):
    """
    计算模型参数（可选含 buffers）的整体 L2 范数，以及全局最小/最大值。
    返回:
      {
        "l2_norm": float,
        "min": float or None,
        "max": float or None,
        "numel": int,
        "per_tensor": Optional[List[dict]]  # per_tensor=True 时提供
      }
    """
    tensors = list(model.parameters())
    if include_buffers:
        tensors += list(model.buffers())

    total_sq = 0.0
    global_min = float("inf")
    global_max = float("-inf")
    total_numel = 0

    per_list = []  # 可选：每个张量的统计

    for name, t in list(model.named_parameters()) + ([("*buffer*", b) for b in model.buffers()] if include_buffers else []):
        if t is None or t.numel() == 0:
            continue
        x = t.detach()
        x32 = x.float()             # 统一到 float32，避免半精度溢出
        total_sq += (x32 * x32).sum().item()
        tmin = x32.min().item()
        tmax = x32.max().item()
        total_numel += x.numel()
        if tmin < global_min: global_min = tmin
        if tmax > global_max: global_max = tmax

        if per_tensor:
            per_list.append({
                "name": name,
                "shape": tuple(x.shape),
                "l2": x32.norm(2).item(),
                "min": tmin,
                "max": tmax,
                "numel": x.numel(),
            })

    l2_norm = math.sqrt(total_sq)
    if total_numel == 0:
        global_min = None
        global_max = None

    out = {
        "l2_norm": l2_norm,
        "min": global_min,
        "max": global_max,
        "numel": total_numel,
    }
    if per_tensor:
        out["per_tensor"] = per_list
    print(out)
    return out